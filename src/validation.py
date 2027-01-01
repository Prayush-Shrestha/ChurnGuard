"""Data validation utilities for ChurnGuard datasets."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Iterable

import pandas as pd

from src.config import (
    ALL_COLUMNS,
    FEATURE_COLUMNS,
    NUMERIC_FEATURES,
    TARGET_COLUMN,
    VALID_CONTRACT_TYPES,
)


class DataValidationError(ValueError):
    """Raised when an input dataset fails schema or quality checks."""


@dataclass(frozen=True)
class ValidationResult:
    """Structured summary of a dataset validation run."""

    is_valid: bool
    row_count: int
    errors: tuple[str, ...] = ()


def validate_dataframe(
    df: pd.DataFrame,
    *,
    require_target: bool = True,
    min_rows: int = 1,
    allowed_contract_types: Iterable[str] = VALID_CONTRACT_TYPES,
) -> ValidationResult:
    """Validate schema, null values, data types, and value ranges.

    Raises:
        DataValidationError: If any validation check fails.
    """
    errors: list[str] = []

    if df is None or not isinstance(df, pd.DataFrame):
        raise DataValidationError("Input data must be a pandas DataFrame.")

    if len(df) < min_rows:
        errors.append(f"Dataset has {len(df)} rows; at least {min_rows} required.")

    expected_cols = list(ALL_COLUMNS if require_target else FEATURE_COLUMNS)
    missing_cols = [col for col in expected_cols if col not in df.columns]
    if missing_cols:
        errors.append(f"Missing required columns: {missing_cols}")

    # Only check column contents if all required columns exist
    if not missing_cols:
        null_counts = df[expected_cols].isna().sum()
        cols_with_nulls = null_counts[null_counts > 0].to_dict()
        if cols_with_nulls:
            errors.append(f"Null values detected: {cols_with_nulls}")

        for col in NUMERIC_FEATURES:
            if not pd.api.types.is_numeric_dtype(df[col]):
                errors.append(f"Column '{col}' must be numeric, got {df[col].dtype}.")
                continue

            if (df[col] < 0).any():
                errors.append(f"Column '{col}' contains negative values.")

        if pd.api.types.is_numeric_dtype(df["monthly_charges"]):
            if (df["monthly_charges"] <= 0).any():
                errors.append("Column 'monthly_charges' must be strictly positive.")

        allowed_set = set(allowed_contract_types)
        invalid_contracts = sorted(
            set(df["contract_type"].dropna().astype(str)) - allowed_set
        )
        if invalid_contracts:
            errors.append(
                f"Invalid values in 'contract_type': {invalid_contracts}. "
                f"Allowed: {sorted(allowed_set)}"
            )

        if require_target:
            unique_targets = set(df[TARGET_COLUMN].dropna().unique())
            if not unique_targets.issubset({0, 1}):
                errors.append(
                    f"Target column '{TARGET_COLUMN}' must contain only 0 and 1, "
                    f"found {sorted(unique_targets)}."
                )

    if errors:
        raise DataValidationError("; ".join(errors))

    return ValidationResult(is_valid=True, row_count=len(df))
