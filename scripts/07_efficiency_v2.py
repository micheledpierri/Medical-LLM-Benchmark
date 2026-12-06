#!/usr/bin/env python3
r"""
07_efficiency_v2.py

Definitive study — Phase 07
Computational efficiency across the 7 evaluable models.

Purpose
-------
Characterize computational efficiency separately from medical accuracy.

Metrics
-------
- Median latency
- Latency IQR
- Latency p90
- Median completion tokens
- Completion-token IQR
- Median tokens/second
- Accuracy-efficiency summary table

No composite efficiency score is created.

OpenBioLLM-8B is excluded because of technical validation failure and is not
part of the definitive comparative analysis.

Requires:
    study_results\*.jsonl
    data\model_summary.csv

Run from:
    <repository root>

NO CLI PARAMETERS.

Outputs:
    analysis\07_efficiency\
        ../../data/efficiency_summary.csv
        efficiency_item_level.csv
        accuracy_efficiency.csv
        SUMMARY.md
"""

from __future__ import annotations

import json
import math
from pathlib import Path

import numpy as np
import pandas as pd


# =============================================================================
# CONFIGURATION
# =============================================================================

ROOT = Path(__file__).resolve().parents[1]
STUDY_RESULTS = ROOT / "study_results"
PHASE01_SUMMARY = ROOT / "data" / "model_summary.csv"
OUTDIR = ROOT / "analysis" / "07_efficiency"

EXPECTED_N = 2500

MODELS = {
    "MediPhi-Instruct-3.8B":
        STUDY_RESULTS / "mediphi-instruct-3.8b-q4km-study-2500-v1.jsonl",

    "Phi-3.5-mini-instruct-3.8B":
        STUDY_RESULTS / "phi-3.5-mini-instruct-q4km-study-2500-v1.jsonl",

    "Llama3.1-Aloe-Beta-8B":
        STUDY_RESULTS / "aloe-beta-8b-q4km-study-2500-v1.jsonl",

    "Meta-Llama-3.1-8B-Instruct":
        STUDY_RESULTS / "llama-3.1-8b-instruct-q4km-study-2500-v1.jsonl",

    "MedGemma-27B-Text-IT":
        STUDY_RESULTS / "medgemma-27b-text-it-q4km-study-2500-v1.jsonl",

    "Muse-Glimmer-30B":
        STUDY_RESULTS / "muse-glimmer-30b-q4km-study-2500-v1.jsonl",

    "Qwen3.8-27B":
        STUDY_RESULTS / "qwen3.8-27b-q4km-study-2500-v1.jsonl",
}

LATENCY_FIELDS = [
    "latency_seconds",
    "latency_s",
    "latency",
    "elapsed_seconds",
]

TOKEN_FIELDS = [
    "completion_tokens",
    "output_tokens",
    "generated_tokens",
    "n_completion_tokens",
]

TPS_FIELDS = [
    "completion_tokens_per_second_end_to_end",
    "completion_tokens_per_second",
    "tokens_per_second",
    "tokens_per_sec",
]


# =============================================================================
# UTILITIES
# =============================================================================

def read_jsonl(path: Path) -> list[dict]:
    rows = []

    with path.open("r", encoding="utf-8-sig") as f:
        for i, line in enumerate(f, 1):
            if not line.strip():
                continue

            obj = json.loads(line)

            if not isinstance(obj, dict):
                raise RuntimeError(
                    f"{path}, line {i}: JSON object expected"
                )

            rows.append(obj)

    return rows


def nested_usage_value(row: dict, key: str):
    usage = row.get("usage")

    if isinstance(usage, dict):
        value = usage.get(key)
        if value is not None:
            return value

    return None


def first_numeric_value(row: dict, fields: list[str]) -> float | None:
    for field in fields:
        value = row.get(field)

        if value is None and field in TOKEN_FIELDS:
            value = nested_usage_value(row, field)

        if value is None:
            continue

        try:
            x = float(value)
        except Exception:
            continue

        if math.isfinite(x):
            return x

    return None


def describe(values: list[float | None]) -> dict:
    arr = np.array(
        [x for x in values if x is not None],
        dtype=float,
    )

    if len(arr) == 0:
        return {
            "n": 0,
            "median": np.nan,
            "q1": np.nan,
            "q3": np.nan,
            "p90": np.nan,
            "mean": np.nan,
        }

    return {
        "n": int(len(arr)),
        "median": float(np.median(arr)),
        "q1": float(np.quantile(arr, 0.25)),
        "q3": float(np.quantile(arr, 0.75)),
        "p90": float(np.quantile(arr, 0.90)),
        "mean": float(np.mean(arr)),
    }


def fmt(value: float, digits: int = 3) -> str:
    if pd.isna(value):
        return "NA"
    return f"{value:.{digits}f}"


# =============================================================================
# MAIN
# =============================================================================

def main() -> int:

    if not PHASE01_SUMMARY.exists():
        raise FileNotFoundError(
            "Missing Phase 01 model summary:\n"
            f"{PHASE01_SUMMARY}\n"
            "Run 01_overall_performance_v2.py first."
        )

    OUTDIR.mkdir(
        parents=True,
        exist_ok=True,
    )

    phase01 = pd.read_csv(PHASE01_SUMMARY)

    accuracy_map = dict(
        zip(
            phase01["model"],
            phase01["accuracy"],
        )
    )

    summary_rows = []
    item_rows = []

    for model, path in MODELS.items():

        if not path.exists():
            raise FileNotFoundError(
                f"Missing definitive result for {model}:\n{path}"
            )

        rows = read_jsonl(path)

        if len(rows) != EXPECTED_N:
            raise RuntimeError(
                f"{model}: expected {EXPECTED_N} rows, found {len(rows)}"
            )

        latency_values = []
        token_values = []
        tps_values = []

        for row in rows:

            latency = first_numeric_value(
                row,
                LATENCY_FIELDS,
            )

            completion_tokens = first_numeric_value(
                row,
                TOKEN_FIELDS,
            )

            tps = first_numeric_value(
                row,
                TPS_FIELDS,
            )

            # If tokens/s is not explicitly available, derive it from
            # completion_tokens / latency when both are valid.
            if (
                tps is None
                and completion_tokens is not None
                and latency is not None
                and latency > 0
            ):
                tps = completion_tokens / latency

            latency_values.append(
                latency
            )

            token_values.append(
                completion_tokens
            )

            tps_values.append(
                tps
            )

            item_rows.append(
                {
                    "model": model,
                    "question_id": row.get("question_id") or row.get("id"),
                    "dataset": row.get("dataset"),
                    "latency_s": latency,
                    "completion_tokens": completion_tokens,
                    "tokens_per_second": tps,
                    "finish_reason": row.get("finish_reason"),
                    "parse_status": row.get("parse_status"),
                }
            )

        latency_stats = describe(
            latency_values
        )

        token_stats = describe(
            token_values
        )

        tps_stats = describe(
            tps_values
        )

        summary_rows.append(
            {
                "model": model,

                "latency_n": latency_stats["n"],
                "latency_median_s": latency_stats["median"],
                "latency_q1_s": latency_stats["q1"],
                "latency_q3_s": latency_stats["q3"],
                "latency_p90_s": latency_stats["p90"],
                "latency_mean_s": latency_stats["mean"],

                "completion_tokens_n": token_stats["n"],
                "completion_tokens_median": token_stats["median"],
                "completion_tokens_q1": token_stats["q1"],
                "completion_tokens_q3": token_stats["q3"],
                "completion_tokens_p90": token_stats["p90"],
                "completion_tokens_mean": token_stats["mean"],

                "tokens_per_second_n": tps_stats["n"],
                "tokens_per_second_median": tps_stats["median"],
                "tokens_per_second_q1": tps_stats["q1"],
                "tokens_per_second_q3": tps_stats["q3"],
                "tokens_per_second_p90": tps_stats["p90"],
                "tokens_per_second_mean": tps_stats["mean"],

                "accuracy": float(
                    accuracy_map[model]
                ),
            }
        )

    summary_df = pd.DataFrame(
        summary_rows
    )

    summary_df.to_csv(
        ROOT / "data" / "efficiency_summary.csv",
        index=False,
    )

    pd.DataFrame(
        item_rows
    ).to_csv(
        OUTDIR / "efficiency_item_level.csv",
        index=False,
    )

    accuracy_efficiency_df = (
        summary_df[
            [
                "model",
                "accuracy",
                "latency_median_s",
                "latency_p90_s",
                "completion_tokens_median",
                "tokens_per_second_median",
            ]
        ]
        .sort_values(
            "accuracy",
            ascending=False,
        )
        .reset_index(drop=True)
    )

    accuracy_efficiency_df.to_csv(
        OUTDIR / "accuracy_efficiency.csv",
        index=False,
    )

    # -------------------------------------------------------------------------
    # Markdown summary
    # -------------------------------------------------------------------------

    md = [
        "# Phase 07 — Computational efficiency",
        "",
        "- Evaluable models: **7**",
        "- Benchmark items per model: **2500**",
        "- Efficiency metrics are descriptive and interpreted separately from accuracy.",
        "",
        "## Efficiency summary",
        "",
        "| Model | Accuracy | Median latency (IQR), s | p90 latency, s | Median completion tokens | Median tokens/s |",
        "|---|---:|---:|---:|---:|---:|",
    ]

    ordered = summary_df.sort_values(
        "latency_median_s",
        ascending=True,
    )

    for _, row in ordered.iterrows():

        md.append(
            f"| {row['model']} | "
            f"{100*row['accuracy']:.2f}% | "
            f"{fmt(row['latency_median_s'])} "
            f"({fmt(row['latency_q1_s'])}–{fmt(row['latency_q3_s'])}) | "
            f"{fmt(row['latency_p90_s'])} | "
            f"{fmt(row['completion_tokens_median'], 1)} | "
            f"{fmt(row['tokens_per_second_median'], 2)} |"
        )

    md += [
        "",
        "## Interpretation rule",
        "",
        (
            "Latency, generated-output length, and token throughput are reported as "
            "separate efficiency dimensions. No composite efficiency score is used."
        ),
        "",
        (
            "Accuracy–efficiency interpretation should therefore consider whether "
            "higher medical-question accuracy is accompanied by clinically or "
            "operationally meaningful increases in latency, output length, or "
            "computational demand."
        ),
        "",
        (
            "The long-model runs were executed in blocks with cooling pauses when "
            "required for thermal stability. These pauses do not affect per-item "
            "latency values reported here."
        ),
    ]

    (OUTDIR / "SUMMARY.md").write_text(
        "\n".join(md) + "\n",
        encoding="utf-8",
    )

    # -------------------------------------------------------------------------
    # Console output
    # -------------------------------------------------------------------------

    print()
    print("PHASE 07 — COMPUTATIONAL EFFICIENCY")
    print("=" * 112)

    for _, row in ordered.iterrows():

        print(
            f"{row['model'][:35]:35s} "
            f"acc={100*row['accuracy']:6.2f}% | "
            f"lat={fmt(row['latency_median_s']):>8s}s | "
            f"p90={fmt(row['latency_p90_s']):>8s}s | "
            f"tokens={fmt(row['completion_tokens_median'],1):>7s} | "
            f"tok/s={fmt(row['tokens_per_second_median'],2):>7s}"
        )

    print()
    print(f"Outputs: {OUTDIR}")

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
