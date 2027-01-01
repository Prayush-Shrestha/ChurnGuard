"""FastAPI model serving service for ChurnGuard."""

from __future__ import annotations

import csv
import json
import threading
from contextlib import asynccontextmanager
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Literal

import mlflow
import mlflow.sklearn
import pandas as pd
from fastapi import FastAPI, HTTPException
from fastapi.responses import HTMLResponse
from mlflow.exceptions import MlflowException
from mlflow.tracking import MlflowClient
from pydantic import BaseModel, Field

from src.config import (
    CHAMPION_ALIAS,
    DRIFT_METRICS_JSON_PATH,
    DRIFT_REPORT_HTML_PATH,
    FEATURE_COLUMNS,
    MLFLOW_TRACKING_URI,
    MODEL_NAME,
    PREDICTIONS_LOG_PATH,
    ensure_directories,
)

PREDICTION_LOG_FIELDS = [
    "timestamp_utc",
    "tenure",
    "monthly_charges",
    "support_tickets",
    "contract_type",
    "usage_hours",
    "churn_probability",
    "churn_prediction",
    "model_version",
]

_log_lock = threading.Lock()


class CustomerFeatures(BaseModel):
    """Input payload schema for customer churn prediction."""

    tenure: int = Field(..., ge=0, le=120, description="Customer tenure in months.")
    monthly_charges: float = Field(
        ..., gt=0.0, le=1000.0, description="Monthly subscription charge in USD."
    )
    support_tickets: int = Field(
        ..., ge=0, le=100, description="Number of support tickets opened recently."
    )
    contract_type: Literal["month-to-month", "one-year", "two-year"] = Field(
        ..., description="Subscription contract commitment."
    )
    usage_hours: float = Field(
        ..., ge=0.0, le=744.0, description="Monthly product usage in hours."
    )

    model_config = {
        "json_schema_extra": {
            "examples": [
                {
                    "tenure": 6,
                    "monthly_charges": 95.5,
                    "support_tickets": 4,
                    "contract_type": "month-to-month",
                    "usage_hours": 14.5,
                }
            ]
        }
    }


class PredictionResponse(BaseModel):
    """Response schema returned by POST /predict."""

    churn_prediction: int
    churn_probability: float
    risk_tier: Literal["low", "medium", "high"]
    model_version: str
    timestamp_utc: str


class HealthResponse(BaseModel):
    """Response schema returned by GET /health."""

    status: str
    model_loaded: bool
    model_name: str
    model_alias: str
    model_version: str | None
    tracking_uri: str


@dataclass
class ModelState:
    """In-memory state holding the currently served MLflow champion model."""

    model: Any | None = None
    model_version: str | None = None
    run_id: str | None = None
    loaded_at_utc: str | None = None
    predictions_log_path: Path = PREDICTIONS_LOG_PATH
    drift_report_html_path: Path = DRIFT_REPORT_HTML_PATH
    drift_metrics_json_path: Path = DRIFT_METRICS_JSON_PATH


state = ModelState()


def load_champion_model(
    *,
    tracking_uri: str = MLFLOW_TRACKING_URI,
    model_name: str = MODEL_NAME,
    champion_alias: str = CHAMPION_ALIAS,
) -> ModelState:
    """Load the champion model from MLflow Model Registry into service state."""
    ensure_directories()
    mlflow.set_tracking_uri(tracking_uri)
    client = MlflowClient(tracking_uri=tracking_uri)

    try:
        version_info = client.get_model_version_by_alias(model_name, champion_alias)
        model_uri = f"models:/{model_name}@{champion_alias}"
        loaded_model = mlflow.sklearn.load_model(model_uri)
    except MlflowException:
        state.model = None
        state.model_version = None
        state.run_id = None
        state.loaded_at_utc = None
        return state

    state.model = loaded_model
    state.model_version = str(version_info.version)
    state.run_id = version_info.run_id
    state.loaded_at_utc = datetime.now(timezone.utc).isoformat()
    return state


def _risk_tier(probability: float) -> Literal["low", "medium", "high"]:
    if probability >= 0.7:
        return "high"
    if probability >= 0.4:
        return "medium"
    return "low"


def append_prediction_log(
    log_path: Path,
    payload: CustomerFeatures,
    *,
    churn_probability: float,
    churn_prediction: int,
    model_version: str,
    timestamp_utc: str,
) -> None:
    """Append a prediction record to CSV in a thread-safe manner."""
    log_path.parent.mkdir(parents=True, exist_ok=True)
    row = {
        "timestamp_utc": timestamp_utc,
        "tenure": payload.tenure,
        "monthly_charges": payload.monthly_charges,
        "support_tickets": payload.support_tickets,
        "contract_type": payload.contract_type,
        "usage_hours": payload.usage_hours,
        "churn_probability": churn_probability,
        "churn_prediction": churn_prediction,
        "model_version": model_version,
    }
    with _log_lock:
        file_exists = log_path.exists() and log_path.stat().st_size > 0
        with log_path.open("a", newline="", encoding="utf-8") as handle:
            writer = csv.DictWriter(handle, fieldnames=PREDICTION_LOG_FIELDS)
            if not file_exists:
                writer.writeheader()
            writer.writerow(row)


@asynccontextmanager
async def lifespan(_app: FastAPI):
    """Load the champion model on startup if not already injected (e.g., in tests)."""
    if state.model is None:
        load_champion_model()
    yield


app = FastAPI(
    title="ChurnGuard Model Serving API",
    description="Real-time customer churn prediction API backed by MLflow Model Registry and Evidently drift reports.",
    version="1.0.0",
    lifespan=lifespan,
)


@app.get("/health", response_model=HealthResponse)
def health() -> HealthResponse:
    """Return service health and currently loaded MLflow model version."""
    return HealthResponse(
        status="ok" if state.model is not None else "degraded",
        model_loaded=state.model is not None,
        model_name=MODEL_NAME,
        model_alias=CHAMPION_ALIAS,
        model_version=state.model_version,
        tracking_uri=MLFLOW_TRACKING_URI,
    )


@app.post("/reload", response_model=HealthResponse)
def reload_model() -> HealthResponse:
    """Reload the latest champion model from MLflow Model Registry."""
    load_champion_model()
    return health()


@app.post("/predict", response_model=PredictionResponse)
def predict(payload: CustomerFeatures) -> PredictionResponse:
    """Predict customer churn probability and class, logging the request to CSV."""
    if state.model is None:
        load_champion_model()
    if state.model is None:
        raise HTTPException(
            status_code=503,
            detail=(
                f"No champion model found for '{MODEL_NAME}@{CHAMPION_ALIAS}'. "
                "Run `python -m src.train` first."
            ),
        )

    input_df = pd.DataFrame([payload.model_dump()])[FEATURE_COLUMNS]

    if hasattr(state.model, "predict_proba"):
        churn_prob = float(state.model.predict_proba(input_df)[0][1])
    else:
        churn_prob = float(state.model.predict(input_df)[0])

    churn_prob = round(churn_prob, 4)
    churn_pred = int(churn_prob >= 0.5)
    timestamp_utc = datetime.now(timezone.utc).isoformat()
    version = state.model_version or "unknown"

    append_prediction_log(
        state.predictions_log_path,
        payload,
        churn_probability=churn_prob,
        churn_prediction=churn_pred,
        model_version=version,
        timestamp_utc=timestamp_utc,
    )

    return PredictionResponse(
        churn_prediction=churn_pred,
        churn_probability=churn_prob,
        risk_tier=_risk_tier(churn_prob),
        model_version=version,
        timestamp_utc=timestamp_utc,
    )


@app.get("/drift-report", response_class=HTMLResponse)
def get_drift_report() -> HTMLResponse:
    """Serve the latest Evidently AI HTML drift report."""
    report_path = state.drift_report_html_path
    if not report_path.exists():
        raise HTTPException(
            status_code=404,
            detail=(
                f"Drift report not found at {report_path}. "
                "Run `python -m src.monitor` or `python -m src.pipeline` first."
            ),
        )
    return HTMLResponse(content=report_path.read_text(encoding="utf-8"))


@app.get("/drift-metrics")
def get_drift_metrics() -> dict[str, Any]:
    """Return the latest JSON drift metrics summary."""
    metrics_path = state.drift_metrics_json_path
    if not metrics_path.exists():
        raise HTTPException(
            status_code=404,
            detail=(
                f"Drift metrics not found at {metrics_path}. "
                "Run `python -m src.monitor` or `python -m src.pipeline` first."
            ),
        )
    return json.loads(metrics_path.read_text(encoding="utf-8"))
