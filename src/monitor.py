"""Data drift monitoring powered by Evidently AI."""

from __future__ import annotations

import argparse
import json
import sys
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import pandas as pd
from evidently import Report
from evidently.presets import DataDriftPreset

if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src.config import (
    DRIFT_METRICS_JSON_PATH,
    DRIFT_REPORT_HTML_PATH,
    FEATURE_COLUMNS,
    INCOMING_DATA_PATH,
    REFERENCE_DATA_PATH,
    ensure_directories,
)
from src.validation import validate_dataframe


def _is_column_drifted(method: str, value: float, threshold: float) -> bool:
    """Interpret Evidently ValueDrift score based on test type (p-value vs distance)."""
    method_lower = method.lower()
    if "p_value" in method_lower or "p-value" in method_lower or "ks" in method_lower or "chisquare" in method_lower or "chi-square" in method_lower or "z-test" in method_lower:
        return bool(value < threshold)
    return bool(value >= threshold)


def run_drift_check(
    reference_df: pd.DataFrame,
    incoming_df: pd.DataFrame,
    *,
    html_report_path: Path = DRIFT_REPORT_HTML_PATH,
    json_metrics_path: Path = DRIFT_METRICS_JSON_PATH,
    drift_share: float = 0.5,
) -> dict[str, Any]:
    """Compare reference and incoming feature distributions with Evidently AI.

    Saves an interactive HTML report and a structured JSON metrics summary,
    and returns the parsed metrics dictionary.
    """
    ensure_directories()
    validate_dataframe(reference_df, require_target=False, min_rows=10)
    validate_dataframe(incoming_df, require_target=False, min_rows=10)

    ref_features = reference_df[FEATURE_COLUMNS].copy()
    cur_features = incoming_df[FEATURE_COLUMNS].copy()

    report = Report(metrics=[DataDriftPreset(drift_share=drift_share)])
    snapshot = report.run(current_data=cur_features, reference_data=ref_features)

    html_report_path.parent.mkdir(parents=True, exist_ok=True)
    json_metrics_path.parent.mkdir(parents=True, exist_ok=True)
    snapshot.save_html(str(html_report_path))

    raw_dict = snapshot.dict()
    drifted_columns_count = 0
    share_of_drifted_columns = 0.0
    column_drifts: dict[str, dict[str, Any]] = {}

    for metric in raw_dict.get("metrics", []):
        config = metric.get("config", {})
        metric_type = str(config.get("type", ""))
        value = metric.get("value")

        if metric_type.endswith("DriftedColumnsCount") and isinstance(value, dict):
            drifted_columns_count = int(round(float(value.get("count", 0))))
            share_of_drifted_columns = round(float(value.get("share", 0.0)), 4)
        elif metric_type.endswith("ValueDrift"):
            col_name = str(config.get("column", "unknown"))
            method = str(config.get("method", "unknown"))
            threshold = float(config.get("threshold", 0.05))
            score = float(value) if value is not None else 0.0
            column_drifts[col_name] = {
                "method": method,
                "threshold": threshold,
                "score": round(score, 6),
                "drifted": _is_column_drifted(method, score, threshold),
            }

    total_columns = len(FEATURE_COLUMNS)
    if drifted_columns_count == 0 and column_drifts:
        drifted_columns_count = sum(1 for info in column_drifts.values() if info["drifted"])
        share_of_drifted_columns = round(drifted_columns_count / total_columns, 4)

    dataset_drift = bool(share_of_drifted_columns >= drift_share)

    summary: dict[str, Any] = {
        "generated_at_utc": datetime.now(timezone.utc).isoformat(),
        "dataset_drift": dataset_drift,
        "drift_share_threshold": drift_share,
        "drifted_columns_count": drifted_columns_count,
        "total_columns": total_columns,
        "share_of_drifted_columns": share_of_drifted_columns,
        "reference_rows": int(len(ref_features)),
        "incoming_rows": int(len(cur_features)),
        "html_report_path": str(html_report_path),
        "column_drifts": column_drifts,
    }

    json_metrics_path.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    return summary


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Run Evidently AI data drift monitoring between reference and incoming data."
    )
    parser.add_argument(
        "--reference",
        type=Path,
        default=REFERENCE_DATA_PATH,
        help="Path to baseline reference CSV (default: data/reference.csv).",
    )
    parser.add_argument(
        "--incoming",
        type=Path,
        default=INCOMING_DATA_PATH,
        help="Path to incoming batch CSV (default: data/incoming.csv).",
    )
    parser.add_argument(
        "--html-out",
        type=Path,
        default=DRIFT_REPORT_HTML_PATH,
        help="Destination path for Evidently HTML drift report.",
    )
    parser.add_argument(
        "--json-out",
        type=Path,
        default=DRIFT_METRICS_JSON_PATH,
        help="Destination path for JSON drift metrics.",
    )
    parser.add_argument(
        "--drift-share",
        type=float,
        default=0.5,
        help="Minimum share of drifted columns required to flag dataset drift.",
    )
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> dict[str, Any]:
    args = parse_args(argv)
    if not args.reference.exists():
        raise FileNotFoundError(f"Reference dataset not found: {args.reference}")
    if not args.incoming.exists():
        raise FileNotFoundError(f"Incoming dataset not found: {args.incoming}")

    reference_df = pd.read_csv(args.reference)
    incoming_df = pd.read_csv(args.incoming)

    summary = run_drift_check(
        reference_df,
        incoming_df,
        html_report_path=args.html_out,
        json_metrics_path=args.json_out,
        drift_share=args.drift_share,
    )

    print(
        f"Drift detected: {summary['dataset_drift']} "
        f"({summary['drifted_columns_count']}/{summary['total_columns']} features drifted, "
        f"share={summary['share_of_drifted_columns']:.2%}) | "
        f"HTML report -> {summary['html_report_path']}"
    )
    return summary


if __name__ == "__main__":
    main()
