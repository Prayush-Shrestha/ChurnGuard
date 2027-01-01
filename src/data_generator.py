"""Synthetic customer churn dataset generator with optional drift injection."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd

# Allow running both as `python -m src.data_generator` and `python src/data_generator.py`
if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src.config import (
    ALL_COLUMNS,
    INCOMING_DATA_PATH,
    REFERENCE_DATA_PATH,
    VALID_CONTRACT_TYPES,
    ensure_directories,
)
from src.validation import validate_dataframe


def _sigmoid(x: np.ndarray) -> np.ndarray:
    return 1.0 / (1.0 + np.exp(-x))


def generate_churn_data(
    n_rows: int = 2000,
    *,
    drift: bool = False,
    seed: int | None = None,
) -> pd.DataFrame:
    """Generate a synthetic customer churn dataset.

    Args:
        n_rows: Number of synthetic customer records to create.
        drift: If True, shift feature distributions (higher monthly charges,
            more support tickets, lower usage hours, and heavier month-to-month
            contract mix) to simulate real-world data drift.
        seed: Optional random seed for reproducibility.

    Returns:
        Validated pandas DataFrame matching ChurnGuard's schema.
    """
    if seed is None:
        seed = 1042 if drift else 42
    rng = np.random.default_rng(seed)

    if not drift:
        contract_probs = [0.55, 0.25, 0.20]
        tenure = rng.integers(1, 73, size=n_rows)
        base_charges = rng.normal(loc=65.0, scale=18.0, size=n_rows)
        support_tickets = rng.poisson(lam=1.5, size=n_rows)
        usage_hours = rng.normal(loc=36.0, scale=13.0, size=n_rows)
    else:
        contract_probs = [0.78, 0.14, 0.08]
        tenure = rng.integers(1, 42, size=n_rows)
        base_charges = rng.normal(loc=98.0, scale=22.0, size=n_rows)
        support_tickets = rng.poisson(lam=4.2, size=n_rows)
        usage_hours = rng.normal(loc=21.0, scale=11.0, size=n_rows)

    contract_type = rng.choice(
        list(VALID_CONTRACT_TYPES), size=n_rows, p=contract_probs
    )

    # Slight pricing adjustment by contract commitment
    contract_charge_adj = np.where(
        contract_type == "month-to-month",
        8.0,
        np.where(contract_type == "one-year", 0.0, -7.0),
    )
    monthly_charges = np.round(
        np.clip(base_charges + contract_charge_adj, 15.0, 220.0), 2
    )
    support_tickets = np.clip(support_tickets, 0, 20).astype(int)
    usage_hours = np.round(np.clip(usage_hours, 0.5, 120.0), 1)

    contract_risk = np.where(
        contract_type == "month-to-month",
        1.15,
        np.where(contract_type == "one-year", -0.15, -1.10),
    )

    # Underlying churn probability driven by realistic business drivers
    logits = (
        -2.35
        - 0.055 * tenure
        + 0.032 * monthly_charges
        + 0.62 * support_tickets
        - 0.048 * usage_hours
        + contract_risk
        + rng.normal(0.0, 0.45, size=n_rows)
    )
    if drift:
        # Slight concept shift alongside covariate shift so retrained models adapt
        logits += 0.015 * np.maximum(monthly_charges - 85.0, 0.0)

    churn_prob = _sigmoid(logits)
    churn = (rng.uniform(0.0, 1.0, size=n_rows) < churn_prob).astype(int)

    df = pd.DataFrame(
        {
            "tenure": tenure.astype(int),
            "monthly_charges": monthly_charges.astype(float),
            "support_tickets": support_tickets.astype(int),
            "usage_hours": usage_hours.astype(float),
            "contract_type": contract_type.astype(str),
            "churn": churn.astype(int),
        }
    )[ALL_COLUMNS]

    validate_dataframe(df, require_target=True)
    return df


def save_dataset(df: pd.DataFrame, output_path: Path) -> Path:
    """Persist dataset to CSV, creating parent directories if needed."""
    output_path.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(output_path, index=False)
    return output_path


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Generate synthetic customer churn data for ChurnGuard."
    )
    parser.add_argument(
        "--rows",
        type=int,
        default=None,
        help="Number of rows to generate (default: 2000 baseline, 1000 drift).",
    )
    parser.add_argument(
        "--drift",
        action="store_true",
        help="Generate an incoming batch with intentional distribution drift.",
    )
    parser.add_argument(
        "--seed",
        type=int,
        default=None,
        help="Random seed for reproducibility.",
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=None,
        help="Output CSV path (defaults to data/reference.csv or data/incoming.csv when --drift is set).",
    )
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> Path:
    ensure_directories()
    args = parse_args(argv)

    n_rows = args.rows if args.rows is not None else (1000 if args.drift else 2000)
    output_path = (
        args.output
        if args.output is not None
        else (INCOMING_DATA_PATH if args.drift else REFERENCE_DATA_PATH)
    )

    df = generate_churn_data(n_rows=n_rows, drift=args.drift, seed=args.seed)
    saved_path = save_dataset(df, output_path)

    mode = "DRIFT" if args.drift else "BASELINE"
    print(
        f"[{mode}] Generated {len(df)} rows -> {saved_path} "
        f"(churn_rate={df['churn'].mean():.2%}, "
        f"avg_monthly_charges=${df['monthly_charges'].mean():.2f}, "
        f"avg_support_tickets={df['support_tickets'].mean():.2f})"
    )
    return saved_path


if __name__ == "__main__":
    main()
