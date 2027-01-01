"""Model training, evaluation, and MLflow Model Registry promotion pipeline."""

from __future__ import annotations

import argparse
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import mlflow
import mlflow.sklearn
import pandas as pd
from mlflow.exceptions import MlflowException
from mlflow.models import infer_signature
from mlflow.tracking import MlflowClient
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, f1_score, precision_score, recall_score, roc_auc_score
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src.config import (
    CATEGORICAL_FEATURES,
    CHAMPION_ALIAS,
    FEATURE_COLUMNS,
    MLFLOW_ARTIFACTS_DIR,
    MLFLOW_EXPERIMENT_NAME,
    MLFLOW_TRACKING_URI,
    MODEL_NAME,
    NUMERIC_FEATURES,
    REFERENCE_DATA_PATH,
    TARGET_COLUMN,
    ensure_directories,
)
from src.validation import validate_dataframe


@dataclass(frozen=True)
class TrainingResult:
    """Summary returned by a training and registration run."""

    run_id: str
    model_name: str
    model_version: str
    metrics: dict[str, float]
    previous_champion_version: str | None
    previous_champion_f1: float | None
    promoted_to_champion: bool


def configure_mlflow(
    tracking_uri: str = MLFLOW_TRACKING_URI,
    experiment_name: str = MLFLOW_EXPERIMENT_NAME,
) -> MlflowClient:
    """Configure MLflow tracking URI and ensure the target experiment exists."""
    ensure_directories()
    mlflow.set_tracking_uri(tracking_uri)
    client = MlflowClient(tracking_uri=tracking_uri)

    experiment = client.get_experiment_by_name(experiment_name)
    if experiment is None:
        artifact_location = (
            MLFLOW_ARTIFACTS_DIR.as_uri()
            if tracking_uri.startswith("sqlite:")
            else None
        )
        client.create_experiment(
            name=experiment_name,
            artifact_location=artifact_location,
        )
    mlflow.set_experiment(experiment_name)
    return client


def build_model_pipeline(
    *,
    n_estimators: int = 150,
    max_depth: int | None = 10,
    min_samples_split: int = 4,
    random_state: int = 42,
) -> Pipeline:
    """Build preprocessing + RandomForestClassifier scikit-learn pipeline."""
    preprocessor = ColumnTransformer(
        transformers=[
            ("num", StandardScaler(), NUMERIC_FEATURES),
            (
                "cat",
                OneHotEncoder(handle_unknown="ignore", sparse_output=False),
                CATEGORICAL_FEATURES,
            ),
        ],
        remainder="drop",
    )

    classifier = RandomForestClassifier(
        n_estimators=n_estimators,
        max_depth=max_depth,
        min_samples_split=min_samples_split,
        class_weight="balanced",
        random_state=random_state,
        n_jobs=-1,
    )

    return Pipeline(
        steps=[
            ("preprocessor", preprocessor),
            ("classifier", classifier),
        ]
    )


def evaluate_model(
    model: Any,
    x_test: pd.DataFrame,
    y_test: pd.Series,
) -> dict[str, float]:
    """Compute classification metrics on a holdout test split."""
    y_pred = model.predict(x_test)
    if hasattr(model, "predict_proba"):
        y_prob = model.predict_proba(x_test)[:, 1]
        roc_auc = float(roc_auc_score(y_test, y_prob))
    else:
        roc_auc = float(roc_auc_score(y_test, y_pred))

    return {
        "accuracy": round(float(accuracy_score(y_test, y_pred)), 4),
        "precision": round(float(precision_score(y_test, y_pred, zero_division=0)), 4),
        "recall": round(float(recall_score(y_test, y_pred, zero_division=0)), 4),
        "f1_score": round(float(f1_score(y_test, y_pred, zero_division=0)), 4),
        "roc_auc": round(roc_auc, 4),
    }


def get_champion_info(
    client: MlflowClient,
    model_name: str = MODEL_NAME,
    champion_alias: str = CHAMPION_ALIAS,
) -> tuple[str | None, float | None]:
    """Retrieve the current champion version and its logged F1 score, if any."""
    try:
        version_info = client.get_model_version_by_alias(model_name, champion_alias)
    except MlflowException:
        return None, None

    logged_f1: float | None = None
    if version_info.run_id:
        try:
            run = client.get_run(version_info.run_id)
            if "f1_score" in run.data.metrics:
                logged_f1 = float(run.data.metrics["f1_score"])
        except MlflowException:
            logged_f1 = None

    return str(version_info.version), logged_f1


def evaluate_champion_on_test_split(
    client: MlflowClient,
    x_test: pd.DataFrame,
    y_test: pd.Series,
    model_name: str = MODEL_NAME,
    champion_alias: str = CHAMPION_ALIAS,
) -> tuple[str | None, float | None]:
    """Evaluate the existing champion on the current test split (falls back to logged F1)."""
    champion_version, logged_f1 = get_champion_info(
        client, model_name=model_name, champion_alias=champion_alias
    )
    if champion_version is None:
        return None, None

    model_uri = f"models:/{model_name}@{champion_alias}"
    try:
        champion_model = mlflow.sklearn.load_model(model_uri)
        champion_metrics = evaluate_model(champion_model, x_test, y_test)
        return champion_version, champion_metrics["f1_score"]
    except Exception:
        return champion_version, logged_f1


def train_and_register(
    df: pd.DataFrame,
    *,
    test_size: float = 0.2,
    n_estimators: int = 150,
    max_depth: int | None = 10,
    min_samples_split: int = 4,
    random_state: int = 42,
    run_name: str = "random-forest-churn",
    tracking_uri: str = MLFLOW_TRACKING_URI,
    experiment_name: str = MLFLOW_EXPERIMENT_NAME,
    model_name: str = MODEL_NAME,
    champion_alias: str = CHAMPION_ALIAS,
    eval_df: pd.DataFrame | None = None,
) -> TrainingResult:
    """Validate data, train a RandomForest pipeline, log to MLflow, and promote if F1 improves.

    Args:
        df: Training dataset containing feature columns and target column `churn`.
        eval_df: Optional dedicated evaluation dataset (e.g., holdout from drifted incoming
            data). When None, a stratified train/test split of `df` is used.
    """
    validate_dataframe(df, require_target=True, min_rows=20)
    if eval_df is not None:
        validate_dataframe(eval_df, require_target=True, min_rows=10)

    client = configure_mlflow(
        tracking_uri=tracking_uri, experiment_name=experiment_name
    )

    if eval_df is None:
        x = df[FEATURE_COLUMNS].copy()
        y = df[TARGET_COLUMN].astype(int).copy()
        x_train, x_test, y_train, y_test = train_test_split(
            x,
            y,
            test_size=test_size,
            random_state=random_state,
            stratify=y,
        )
    else:
        x_train = df[FEATURE_COLUMNS].copy()
        y_train = df[TARGET_COLUMN].astype(int).copy()
        x_test = eval_df[FEATURE_COLUMNS].copy()
        y_test = eval_df[TARGET_COLUMN].astype(int).copy()

    pipeline = build_model_pipeline(
        n_estimators=n_estimators,
        max_depth=max_depth,
        min_samples_split=min_samples_split,
        random_state=random_state,
    )
    pipeline.fit(x_train, y_train)
    metrics = evaluate_model(pipeline, x_test, y_test)

    # Compare candidate against current champion on the exact same test split
    prev_champion_version, prev_champion_f1 = evaluate_champion_on_test_split(
        client,
        x_test,
        y_test,
        model_name=model_name,
        champion_alias=champion_alias,
    )

    should_promote = (
        prev_champion_version is None
        or prev_champion_f1 is None
        or metrics["f1_score"] > prev_champion_f1
    )

    signature = infer_signature(x_train, pipeline.predict_proba(x_train))

    with mlflow.start_run(run_name=run_name) as active_run:
        run_id = active_run.info.run_id
        mlflow.log_params(
            {
                "model_type": "RandomForestClassifier",
                "n_estimators": n_estimators,
                "max_depth": max_depth if max_depth is not None else "None",
                "min_samples_split": min_samples_split,
                "test_size": test_size,
                "random_state": random_state,
                "train_rows": len(x_train),
                "test_rows": len(x_test),
            }
        )
        mlflow.log_metrics(metrics)
        if prev_champion_f1 is not None:
            mlflow.log_metric("previous_champion_f1", prev_champion_f1)

        model_info = mlflow.sklearn.log_model(
            sk_model=pipeline,
            name="model",
            signature=signature,
            input_example=x_train.head(3),
            registered_model_name=model_name,
            skops_trusted_types=["sklearn.tree._tree.Tree"],
        )

        # Resolve registered model version created by log_model
        model_version = str(model_info.registered_model_version)
        if not model_version or model_version == "None":
            versions = client.search_model_versions(f"name='{model_name}'")
            matching = [v for v in versions if v.run_id == run_id]
            if matching:
                model_version = str(matching[0].version)
            else:
                model_version = str(max(int(v.version) for v in versions))

        mlflow.set_tags(
            {
                "model_name": model_name,
                "model_version": model_version,
                "promoted_to_champion": str(should_promote).lower(),
            }
        )

        if should_promote:
            client.set_registered_model_alias(
                name=model_name,
                alias=champion_alias,
                version=model_version,
            )
            client.set_model_version_tag(
                name=model_name,
                version=model_version,
                key="deployment_status",
                value="Production",
            )
        else:
            client.set_model_version_tag(
                name=model_name,
                version=model_version,
                key="deployment_status",
                value="Challenger",
            )

    return TrainingResult(
        run_id=run_id,
        model_name=model_name,
        model_version=model_version,
        metrics=metrics,
        previous_champion_version=prev_champion_version,
        previous_champion_f1=prev_champion_f1,
        promoted_to_champion=should_promote,
    )


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Train and register the ChurnGuard RandomForest model in MLflow."
    )
    parser.add_argument(
        "--data",
        type=Path,
        default=REFERENCE_DATA_PATH,
        help="Path to the training CSV dataset (default: data/reference.csv).",
    )
    parser.add_argument("--n-estimators", type=int, default=150)
    parser.add_argument("--max-depth", type=int, default=10)
    parser.add_argument("--min-samples-split", type=int, default=4)
    parser.add_argument("--test-size", type=float, default=0.2)
    parser.add_argument("--random-state", type=int, default=42)
    parser.add_argument("--run-name", type=str, default="random-forest-churn")
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> TrainingResult:
    args = parse_args(argv)
    if not args.data.exists():
        raise FileNotFoundError(
            f"Training dataset not found at {args.data}. "
            "Run `python -m src.data_generator` first."
        )

    df = pd.read_csv(args.data)
    result = train_and_register(
        df,
        test_size=args.test_size,
        n_estimators=args.n_estimators,
        max_depth=args.max_depth,
        min_samples_split=args.min_samples_split,
        random_state=args.random_state,
        run_name=args.run_name,
    )

    status = (
        f"PROMOTED to @{CHAMPION_ALIAS} (Production)"
        if result.promoted_to_champion
        else f"NOT promoted (current @{CHAMPION_ALIAS} v{result.previous_champion_version} F1={result.previous_champion_f1:.4f} >= {result.metrics['f1_score']:.4f})"
    )
    print(
        f"Registered {result.model_name} v{result.model_version} "
        f"(run_id={result.run_id}) | "
        f"Accuracy={result.metrics['accuracy']:.4f}, "
        f"F1={result.metrics['f1_score']:.4f}, "
        f"ROC-AUC={result.metrics['roc_auc']:.4f} | {status}"
    )
    return result


if __name__ == "__main__":
    main()
