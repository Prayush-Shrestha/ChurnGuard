"""Unit tests for the FastAPI model serving endpoints."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
import pytest
from fastapi.testclient import TestClient

from src import api as api_module


class DummyChurnModel:
    """Deterministic stub model implementing sklearn predict/predict_proba."""

    def predict_proba(self, df: pd.DataFrame) -> np.ndarray:
        probs = []
        for _, row in df.iterrows():
            score = 0.82 if (row["support_tickets"] >= 3 or row["contract_type"] == "month-to-month") else 0.18
            probs.append([1.0 - score, score])
        return np.array(probs, dtype=float)

    def predict(self, df: pd.DataFrame) -> np.ndarray:
        return (self.predict_proba(df)[:, 1] >= 0.5).astype(int)


@pytest.fixture()
def test_client(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> tuple[TestClient, Path, Path]:
    log_path = tmp_path / "predictions_log.csv"
    report_html_path = tmp_path / "drift_report.html"
    metrics_json_path = tmp_path / "drift_metrics.json"

    monkeypatch.setattr(api_module.state, "model", DummyChurnModel())
    monkeypatch.setattr(api_module.state, "model_version", "99")
    monkeypatch.setattr(api_module.state, "run_id", "test-run-id")
    monkeypatch.setattr(api_module.state, "predictions_log_path", log_path)
    monkeypatch.setattr(api_module.state, "drift_report_html_path", report_html_path)
    monkeypatch.setattr(api_module.state, "drift_metrics_json_path", metrics_json_path)

    with TestClient(api_module.app) as client:
        yield client, log_path, report_html_path


def test_health_endpoint_reports_loaded_model(
    test_client: tuple[TestClient, Path, Path],
) -> None:
    client, _, _ = test_client
    response = client.get("/health")
    assert response.status_code == 200
    body = response.json()
    assert body["status"] == "ok"
    assert body["model_loaded"] is True
    assert body["model_version"] == "99"


def test_predict_endpoint_returns_prediction_and_logs_csv(
    test_client: tuple[TestClient, Path, Path],
) -> None:
    client, log_path, _ = test_client
    payload = {
        "tenure": 4,
        "monthly_charges": 99.5,
        "support_tickets": 5,
        "contract_type": "month-to-month",
        "usage_hours": 12.0,
    }

    response = client.post("/predict", json=payload)
    assert response.status_code == 200
    body = response.json()
    assert body["churn_prediction"] == 1
    assert 0.0 <= body["churn_probability"] <= 1.0
    assert body["risk_tier"] == "high"
    assert body["model_version"] == "99"
    assert "timestamp_utc" in body

    assert log_path.exists()
    logged_df = pd.read_csv(log_path)
    assert len(logged_df) == 1
    assert int(logged_df.loc[0, "tenure"]) == 4
    assert float(logged_df.loc[0, "monthly_charges"]) == 99.5
    assert int(logged_df.loc[0, "churn_prediction"]) == 1
    assert str(logged_df.loc[0, "model_version"]) == "99"


def test_predict_endpoint_rejects_invalid_payload(
    test_client: tuple[TestClient, Path, Path],
) -> None:
    client, _, _ = test_client
    invalid_payload = {
        "tenure": -5,
        "monthly_charges": 50.0,
        "support_tickets": 1,
        "contract_type": "lifetime",
        "usage_hours": 20.0,
    }

    response = client.post("/predict", json=invalid_payload)
    assert response.status_code == 422


def test_drift_report_endpoint_serves_html_or_404(
    test_client: tuple[TestClient, Path, Path],
) -> None:
    client, _, report_html_path = test_client

    # Missing report -> 404
    missing_resp = client.get("/drift-report")
    assert missing_resp.status_code == 404

    # Present report -> 200 HTML
    report_html_path.write_text("<html><body><h1>Drift Report</h1></body></html>", encoding="utf-8")
    ok_resp = client.get("/drift-report")
    assert ok_resp.status_code == 200
    assert "text/html" in ok_resp.headers["content-type"]
    assert "Drift Report" in ok_resp.text
