"""Unit tests for data generation and schema/quality validation."""

from __future__ import annotations

import pandas as pd
import pytest

from src.config import ALL_COLUMNS, FEATURE_COLUMNS
from src.data_generator import generate_churn_data
from src.validation import DataValidationError, validate_dataframe


def test_generate_baseline_data_is_valid() -> None:
    df = generate_churn_data(n_rows=200, drift=False, seed=42)
    assert len(df) == 200
    assert list(df.columns) == ALL_COLUMNS
    result = validate_dataframe(df, require_target=True)
    assert result.is_valid is True
    assert result.row_count == 200


def test_generate_drift_data_shifts_distributions() -> None:
    baseline = generate_churn_data(n_rows=500, drift=False, seed=42)
    drifted = generate_churn_data(n_rows=500, drift=True, seed=1042)

    assert drifted["monthly_charges"].mean() > baseline["monthly_charges"].mean() + 15.0
    assert drifted["support_tickets"].mean() > baseline["support_tickets"].mean() + 1.5
    assert drifted["usage_hours"].mean() < baseline["usage_hours"].mean() - 8.0


def test_validation_rejects_missing_columns() -> None:
    df = generate_churn_data(n_rows=20, drift=False, seed=1).drop(columns=["tenure"])
    with pytest.raises(DataValidationError, match="Missing required columns"):
        validate_dataframe(df, require_target=True)


def test_validation_rejects_null_values() -> None:
    df = generate_churn_data(n_rows=20, drift=False, seed=2)
    df.loc[0, "monthly_charges"] = None
    with pytest.raises(DataValidationError, match="Null values detected"):
        validate_dataframe(df, require_target=True)


def test_validation_rejects_negative_values() -> None:
    df = generate_churn_data(n_rows=20, drift=False, seed=3)
    df.loc[0, "support_tickets"] = -1
    with pytest.raises(DataValidationError, match="negative values"):
        validate_dataframe(df, require_target=True)


def test_validation_rejects_invalid_contract_type() -> None:
    df = generate_churn_data(n_rows=20, drift=False, seed=4)
    df.loc[0, "contract_type"] = "five-year"
    with pytest.raises(DataValidationError, match="Invalid values in 'contract_type'"):
        validate_dataframe(df, require_target=True)


def test_validation_rejects_invalid_target_values() -> None:
    df = generate_churn_data(n_rows=20, drift=False, seed=5)
    df.loc[0, "churn"] = 2
    with pytest.raises(DataValidationError, match="must contain only 0 and 1"):
        validate_dataframe(df, require_target=True)


def test_validation_allows_inference_dataframe_without_target() -> None:
    df = generate_churn_data(n_rows=10, drift=False, seed=6)[FEATURE_COLUMNS]
    result = validate_dataframe(df, require_target=False)
    assert result.is_valid is True
    assert result.row_count == 10


def test_validation_rejects_empty_dataframe() -> None:
    df = pd.DataFrame(columns=ALL_COLUMNS)
    with pytest.raises(DataValidationError, match="at least 1 required"):
        validate_dataframe(df, require_target=True)
