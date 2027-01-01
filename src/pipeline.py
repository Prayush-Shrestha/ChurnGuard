"""Prefect orchestration flow: Ingest -> Validate -> Check Drift -> Retrain & Promote."""

from __future__ import annotations

import argparse
import os
import sys
from pathlib import Path
from typing import Any

if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

# Keep Prefect's local ephemeral SQLite state inside the project directory
_PROJECT_ROOT = Path(__file__).resolve().parent.parent
_PREFECT_HOME = _PROJECT_ROOT / ".prefect"
_PREFECT_HOME.mkdir(parents=True, exist_ok=True)
os.environ.setdefault("PREFECT_HOME", str(_PREFECT_HOME))
os.environ.setdefault("PREFECT_SERVER_ANALYTICS_ENABLED", "false")

import pandas as pd
from prefect import flow, get_run_logger, task
from sklearn.model_selection import train_test_split

from src.config import (
    DRIFT_METRICS_JSON_PATH,
    DRIFT_REPORT_HTML_PATH,
    INCOMING_DATA_PATH,
    REFERENCE_DATA_PATH,
    TARGET_COLUMN,
    ensure_directories,
)
from src.data_generator import generate_churn_data, save_dataset
from src.monitor import run_drift_check
from src.train import TrainingResult, train_and_register
from src.validation import validate_dataframe


@task(name="ingest-datasets")
def ingest_datasets(
    reference_path: Path = REFERENCE_DATA_PATH,
    incoming_path: Path = INCOMING_DATA_PATH,
    *,
    generate_missing: bool = False,
    simulate_drift: bool = False,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Load reference and incoming datasets, optionally generating them if missing."""
    logger = get_run_logger()
    ensure_directories()

    if not reference_path.exists():
        if not generate_missing:
            raise FileNotFoundError(
                f"Reference dataset missing at {reference_path}. "
                "Run `python -m src.data_generator` or pass `--generate-missing`."
            )
        logger.info("Generating baseline reference dataset at %s", reference_path)
        ref_df = generate_churn_data(n_rows=2000, drift=False)
        save_dataset(ref_df, reference_path)

    if simulate_drift or not incoming_path.exists():
        if not simulate_drift and not generate_missing:
            raise FileNotFoundError(
                f"Incoming dataset missing at {incoming_path}. "
                "Run `python -m src.data_generator --drift` or pass `--simulate-drift`."
            )
        logger.info(
            "Generating incoming dataset (drift=%s) at %s",
            simulate_drift,
            incoming_path,
        )
        inc_df = generate_churn_data(n_rows=1000, drift=simulate_drift)
        save_dataset(inc_df, incoming_path)

    reference_df = pd.read_csv(reference_path)
    incoming_df = pd.read_csv(incoming_path)
    logger.info(
        "Ingested reference (%d rows) and incoming (%d rows) datasets.",
        len(reference_df),
        len(incoming_df),
    )
    return reference_df, incoming_df


@task(name="validate-datasets")
def validate_datasets(
    reference_df: pd.DataFrame,
    incoming_df: pd.DataFrame,
) -> dict[str, int]:
    """Validate schema, nulls, types, and ranges on both reference and incoming data."""
    logger = get_run_logger()
    ref_res = validate_dataframe(reference_df, require_target=True, min_rows=20)
    inc_res = validate_dataframe(incoming_df, require_target=True, min_rows=20)
    logger.info(
        "Validation passed: reference=%d rows, incoming=%d rows.",
        ref_res.row_count,
        inc_res.row_count,
    )
    return {
        "reference_rows": ref_res.row_count,
        "incoming_rows": inc_res.row_count,
    }


@task(name="detect-data-drift")
def detect_data_drift(
    reference_df: pd.DataFrame,
    incoming_df: pd.DataFrame,
    *,
    html_report_path: Path = DRIFT_REPORT_HTML_PATH,
    json_metrics_path: Path = DRIFT_METRICS_JSON_PATH,
    drift_share: float = 0.5,
) -> dict[str, Any]:
    """Run Evidently AI drift detection and persist HTML + JSON artifacts."""
    logger = get_run_logger()
    drift_summary = run_drift_check(
        reference_df,
        incoming_df,
        html_report_path=html_report_path,
        json_metrics_path=json_metrics_path,
        drift_share=drift_share,
    )
    logger.info(
        "Drift check complete: dataset_drift=%s (%d/%d columns drifted, share=%.2f%%)",
        drift_summary["dataset_drift"],
        drift_summary["drifted_columns_count"],
        drift_summary["total_columns"],
        drift_summary["share_of_drifted_columns"] * 100.0,
    )
    return drift_summary


@task(name="retrain-and-promote")
def retrain_and_promote(
    reference_df: pd.DataFrame,
    incoming_df: pd.DataFrame,
    *,
    random_state: int = 42,
) -> TrainingResult:
    """Retrain on adapted dataset, evaluate candidate vs champion on latest holdout, and promote if F1 improves."""
    logger = get_run_logger()

    # Hold out 25% of incoming data to evaluate both old champion and new candidate fairly
    incoming_train, incoming_eval = train_test_split(
        incoming_df,
        test_size=0.25,
        random_state=random_state,
        stratify=incoming_df[TARGET_COLUMN],
    )
    combined_train = pd.concat(
        [reference_df.sample(frac=0.35, random_state=random_state), incoming_train],
        ignore_index=True,
    )

    result = train_and_register(
        combined_train,
        eval_df=incoming_eval,
        n_estimators=200,
        max_depth=12,
        min_samples_split=4,
        random_state=random_state,
        run_name="drift-triggered-retrain",
    )

    logger.info(
        "Retraining complete: %s v%s | candidate F1=%.4f vs previous champion F1=%s | promoted=%s",
        result.model_name,
        result.model_version,
        result.metrics["f1_score"],
        (
            f"{result.previous_champion_f1:.4f}"
            if result.previous_champion_f1 is not None
            else "N/A"
        ),
        result.promoted_to_champion,
    )
    return result


@flow(name="churnguard-mlops-pipeline")
def churnguard_pipeline(
    reference_path: Path = REFERENCE_DATA_PATH,
    incoming_path: Path = INCOMING_DATA_PATH,
    *,
    drift_share: float = 0.5,
    generate_missing: bool = False,
    simulate_drift: bool = False,
    force_retrain: bool = False,
) -> dict[str, Any]:
    """End-to-end MLOps pipeline: Ingest -> Validate -> Check Drift -> Retrain & Promote."""
    logger = get_run_logger()

    reference_df, incoming_df = ingest_datasets(
        reference_path=reference_path,
        incoming_path=incoming_path,
        generate_missing=generate_missing,
        simulate_drift=simulate_drift,
    )
    validation_summary = validate_datasets(reference_df, incoming_df)
    drift_summary = detect_data_drift(
        reference_df,
        incoming_df,
        drift_share=drift_share,
    )

    retraining_result: TrainingResult | None = None
    if drift_summary["dataset_drift"] or force_retrain:
        reason = "data drift detected" if drift_summary["dataset_drift"] else "force_retrain enabled"
        logger.warning("Triggering automated retraining (%s).", reason)
        retraining_result = retrain_and_promote(reference_df, incoming_df)
    else:
        logger.info("No significant data drift detected. Keeping current champion model.")

    return {
        "validation": validation_summary,
        "drift": drift_summary,
        "retrained": retraining_result is not None,
        "training_result": (
            {
                "run_id": retraining_result.run_id,
                "model_name": retraining_result.model_name,
                "model_version": retraining_result.model_version,
                "metrics": retraining_result.metrics,
                "previous_champion_version": retraining_result.previous_champion_version,
                "previous_champion_f1": retraining_result.previous_champion_f1,
                "promoted_to_champion": retraining_result.promoted_to_champion,
            }
            if retraining_result is not None
            else None
        ),
    }


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Run the ChurnGuard Prefect drift monitoring and auto-retraining flow."
    )
    parser.add_argument("--reference", type=Path, default=REFERENCE_DATA_PATH)
    parser.add_argument("--incoming", type=Path, default=INCOMING_DATA_PATH)
    parser.add_argument("--drift-share", type=float, default=0.5)
    parser.add_argument(
        "--generate-missing",
        action="store_true",
        help="Generate baseline/incoming CSVs if they do not exist yet.",
    )
    parser.add_argument(
        "--simulate-drift",
        action="store_true",
        help="Generate a fresh drifted incoming batch before running the pipeline.",
    )
    parser.add_argument(
        "--force-retrain",
        action="store_true",
        help="Run retraining even if dataset drift is not detected.",
    )
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> dict[str, Any]:
    args = parse_args(argv)
    summary = churnguard_pipeline(
        reference_path=args.reference,
        incoming_path=args.incoming,
        drift_share=args.drift_share,
        generate_missing=args.generate_missing,
        simulate_drift=args.simulate_drift,
        force_retrain=args.force_retrain,
    )
    print("Pipeline run summary:")
    print(f"  Drift detected : {summary['drift']['dataset_drift']}")
    print(f"  Retrained      : {summary['retrained']}")
    if summary["training_result"]:
        tr = summary["training_result"]
        print(
            f"  New Version    : {tr['model_name']} v{tr['model_version']} "
            f"(F1={tr['metrics']['f1_score']:.4f}, promoted={tr['promoted_to_champion']})"
        )
    return summary


if __name__ == "__main__":
    main()
