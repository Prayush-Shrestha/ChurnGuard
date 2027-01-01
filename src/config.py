"""Central configuration for ChurnGuard MLOps pipeline."""

from __future__ import annotations

import os
from pathlib import Path

BASE_DIR = Path(__file__).resolve().parent.parent

DATA_DIR = Path(os.getenv("CHURNGUARD_DATA_DIR", BASE_DIR / "data"))
REPORTS_DIR = Path(os.getenv("CHURNGUARD_REPORTS_DIR", BASE_DIR / "reports"))

REFERENCE_DATA_PATH = DATA_DIR / "reference.csv"
INCOMING_DATA_PATH = DATA_DIR / "incoming.csv"
PREDICTIONS_LOG_PATH = DATA_DIR / "predictions_log.csv"

DRIFT_REPORT_HTML_PATH = REPORTS_DIR / "drift_report.html"
DRIFT_METRICS_JSON_PATH = REPORTS_DIR / "drift_metrics.json"

MLFLOW_DB_PATH = BASE_DIR / "mlflow.db"
MLFLOW_ARTIFACTS_DIR = BASE_DIR / "mlartifacts"

DEFAULT_TRACKING_URI = f"sqlite:///{MLFLOW_DB_PATH.as_posix()}"
MLFLOW_TRACKING_URI = os.getenv("MLFLOW_TRACKING_URI", DEFAULT_TRACKING_URI)
MLFLOW_EXPERIMENT_NAME = os.getenv("MLFLOW_EXPERIMENT_NAME", "ChurnGuard")

MODEL_NAME = os.getenv("CHURNGUARD_MODEL_NAME", "ChurnGuardModel")
CHAMPION_ALIAS = os.getenv("CHURNGUARD_CHAMPION_ALIAS", "champion")

NUMERIC_FEATURES = [
    "tenure",
    "monthly_charges",
    "support_tickets",
    "usage_hours",
]
CATEGORICAL_FEATURES = ["contract_type"]
FEATURE_COLUMNS = NUMERIC_FEATURES + CATEGORICAL_FEATURES
TARGET_COLUMN = "churn"
ALL_COLUMNS = FEATURE_COLUMNS + [TARGET_COLUMN]

VALID_CONTRACT_TYPES = ("month-to-month", "one-year", "two-year")


def ensure_directories() -> None:
    """Create required local data, reports, and artifact directories."""
    DATA_DIR.mkdir(parents=True, exist_ok=True)
    REPORTS_DIR.mkdir(parents=True, exist_ok=True)
    MLFLOW_ARTIFACTS_DIR.mkdir(parents=True, exist_ok=True)
