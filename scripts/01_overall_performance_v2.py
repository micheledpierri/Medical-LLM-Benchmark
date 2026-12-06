#!/usr/bin/env python3
r"""
01_overall_performance_v2.py

Definitive study — Phase 01
Overall performance, canonical scoring, technical audit, and creation of the
standardized paired item-by-model matrix for the 7 evaluable models.

Study cohort
------------
Initially selected models: 8
Evaluable in comparative analysis: 7

OpenBioLLM-8B is NOT included in comparative accuracy analyses because technical
validation demonstrated systematic failure to terminate reliably in the local
GGUF/llama.cpp environment, including under a Llama-3-compatible native-format
smoke test. Its prior JSON-only benchmark result is therefore not interpreted
as medical accuracy and is not included here.

Run from:
    <repository root>

NO CLI PARAMETERS.

Outputs:
    analysis\01_overall_performance\
        ../../data/model_summary.csv
        ../../data/item_model_matrix.csv
        analysis_manifest.json
        SUMMARY.md
        <model>.* canonical scorer outputs
"""

from __future__ import annotations

import csv
import hashlib
import importlib.util
import json
import math
from pathlib import Path
from typing import Any

import numpy as np
from statsmodels.stats.contingency_tables import cochrans_q


# =============================================================================
# PATHS AND FROZEN STUDY CONFIGURATION
# =============================================================================

ROOT = Path(__file__).resolve().parents[1]
STUDY_RESULTS = ROOT / "study_results"
OUTDIR = ROOT / "analysis" / "01_overall_performance"

BATCH = ROOT / "data" / "batches" / "medical_confirmatory_2500_v1.jsonl"
ANSWER_KEY = ROOT / "data" / "processed" / "answer_key.jsonl"
RECORDS = ROOT / "data" / "processed" / "records.jsonl"
MEDCALC_RAW = ROOT / "data" / "raw" / "medcalc_bench" / "test_test_data.csv"
SCORER = ROOT / "scripts" / "medical_llm_scorer.py"

EXPECTED_N = 2500

EXPECTED_BATCH_SHA256 = (
    "d897e51a7911d68efc511c5efd73157d30067b7a62979240152895460895ba87"
)

INITIAL_CANDIDATE_MODELS = 8
EVALUABLE_MODELS = 7

EXCLUDED_MODEL = {
    "model": "OpenBioLLM-8B",
    "reason": (
        "Technical validation failure: systematic non-termination / output-format "
        "incompatibility in the local GGUF/llama.cpp environment, persisting under "
        "Llama-3-compatible native-format validation."
    ),
    "comparative_accuracy_included": False,
}


# =============================================================================
# DEFINITIVE EVALUABLE MODELS
# =============================================================================

MODELS = {
    "MediPhi-Instruct-3.8B": {
        "class": "medical",
        "size_stratum": "small_4B",
        "path": STUDY_RESULTS
        / "mediphi-instruct-3.8b-q4km-study-2500-v1.jsonl",
    },
    "Phi-3.5-mini-instruct-3.8B": {
        "class": "general",
        "size_stratum": "small_4B",
        "path": STUDY_RESULTS
        / "phi-3.5-mini-instruct-q4km-study-2500-v1.jsonl",
    },
    "Llama3.1-Aloe-Beta-8B": {
        "class": "medical",
        "size_stratum": "medium_8B",
        "path": STUDY_RESULTS
        / "aloe-beta-8b-q4km-study-2500-v1.jsonl",
    },
    "Meta-Llama-3.1-8B-Instruct": {
        "class": "general",
        "size_stratum": "medium_8B",
        "path": STUDY_RESULTS
        / "llama-3.1-8b-instruct-q4km-study-2500-v1.jsonl",
    },
    "MedGemma-27B-Text-IT": {
        "class": "medical",
        "size_stratum": "large_27_30B",
        "path": STUDY_RESULTS
        / "medgemma-27b-text-it-q4km-study-2500-v1.jsonl",
    },
    "Muse-Glimmer-30B": {
        "class": "general",
        "size_stratum": "large_27_30B",
        "path": STUDY_RESULTS
        / "muse-glimmer-30b-q4km-study-2500-v1.jsonl",
    },
    "Qwen3.8-27B": {
        "class": "general",
        "size_stratum": "large_27_30B",
        "path": STUDY_RESULTS
        / "qwen3.8-27b-q4km-study-2500-v1.jsonl",
    },
}


# =============================================================================
# UTILITIES
# =============================================================================

def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for block in iter(lambda: f.read(1024 * 1024), b""):
            h.update(block)
    return h.hexdigest()


def read_jsonl(path: Path) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []

    with path.open("r", encoding="utf-8-sig") as f:
        for line_number, line in enumerate(f, 1):
            if not line.strip():
                continue

            obj = json.loads(line)

            if not isinstance(obj, dict):
                raise ValueError(
                    f"{path}: line {line_number} is not a JSON object"
                )

            rows.append(obj)

    return rows


def qid(row: dict[str, Any]) -> str:
    return str(row.get("question_id") or row.get("id") or "")


def safe_float(value: Any) -> float | None:
    try:
        x = float(value)
        return x if math.isfinite(x) else None
    except Exception:
        return None


def load_scorer():
    spec = importlib.util.spec_from_file_location(
        "medical_llm_scorer",
        SCORER,
    )

    if spec is None or spec.loader is None:
        raise RuntimeError(f"Cannot import scorer: {SCORER}")

    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)

    return module


def clean_filename(model: str) -> str:
    return (
        model.replace("/", "_")
        .replace("\\", "_")
        .replace(" ", "_")
        .replace(":", "_")
    )


def format_p(p: float) -> str:
    if p < 0.001:
        return "<0.001"
    return f"{p:.4f}"


# =============================================================================
# MAIN
# =============================================================================

def main() -> int:

    # -------------------------------------------------------------------------
    # Prepare clean output directory
    # -------------------------------------------------------------------------

    OUTDIR.mkdir(parents=True, exist_ok=True)

    # -------------------------------------------------------------------------
    # Validate required source files
    # -------------------------------------------------------------------------

    required = [
        BATCH,
        ANSWER_KEY,
        RECORDS,
        MEDCALC_RAW,
        SCORER,
    ]

    for path in required:
        if not path.exists():
            raise FileNotFoundError(f"Missing required file: {path}")

    for model, meta in MODELS.items():
        if not meta["path"].exists():
            raise FileNotFoundError(
                f"Missing definitive result for {model}:\n{meta['path']}"
            )

    # -------------------------------------------------------------------------
    # Frozen batch integrity
    # -------------------------------------------------------------------------

    batch_sha = sha256_file(BATCH)

    if batch_sha != EXPECTED_BATCH_SHA256:
        raise RuntimeError(
            "Frozen batch SHA-256 mismatch.\n"
            f"Expected: {EXPECTED_BATCH_SHA256}\n"
            f"Observed: {batch_sha}"
        )

    batch_rows = read_jsonl(BATCH)
    batch_ids = [qid(row) for row in batch_rows]

    if len(batch_rows) != EXPECTED_N:
        raise RuntimeError(
            f"Frozen benchmark expected N={EXPECTED_N}, "
            f"found N={len(batch_rows)}"
        )

    if len(set(batch_ids)) != EXPECTED_N:
        raise RuntimeError(
            "Frozen benchmark contains duplicate or missing question IDs."
        )

    # -------------------------------------------------------------------------
    # Canonical scoring
    # -------------------------------------------------------------------------

    scorer = load_scorer()

    model_summaries: list[dict[str, Any]] = []
    model_scored: dict[str, dict[str, dict[str, Any]]] = {}

    manifest: dict[str, Any] = {
        "script": "01_overall_performance_v2.py",
        "script_version": "v2",
        "study_status": "definitive",
        "initial_candidate_models": INITIAL_CANDIDATE_MODELS,
        "evaluable_models": EVALUABLE_MODELS,
        "excluded_model": EXCLUDED_MODEL,
        "batch": {
            "path": str(BATCH.relative_to(ROOT)),
            "n": EXPECTED_N,
            "sha256": batch_sha,
        },
        "primary_policy": {
            "invalid_is_incorrect": True,
            "truncated_outputs_retained": True,
            "post_hoc_answer_recovery": False,
            "excluded_models_not_entered_into_comparative_accuracy_analysis": True,
        },
        "models": {},
    }

    for model, meta in MODELS.items():

        prediction_path = meta["path"]

        raw_rows = read_jsonl(prediction_path)
        raw_ids = [qid(row) for row in raw_rows]

        # Exact frozen-set audit
        if len(raw_rows) != EXPECTED_N:
            raise RuntimeError(
                f"{model}: expected {EXPECTED_N} rows, found {len(raw_rows)}"
            )

        if len(set(raw_ids)) != EXPECTED_N:
            raise RuntimeError(
                f"{model}: duplicate or missing question IDs detected"
            )

        if set(raw_ids) != set(batch_ids):
            raise RuntimeError(
                f"{model}: prediction IDs do not match frozen benchmark"
            )

        # Run canonical scorer
        prefix = OUTDIR / clean_filename(model)

        args = type(
            "Args",
            (),
            {
                "predictions": str(prediction_path),
                "answer_key": str(ANSWER_KEY),
                "records": str(RECORDS),
                "medcalc_raw": str(MEDCALC_RAW),
                "output_prefix": str(prefix),
            },
        )()

        scorer.score_command(args)

        summary_path = Path(str(prefix) + ".summary.json")
        scored_path = Path(str(prefix) + ".scored.jsonl")

        if not summary_path.exists():
            raise RuntimeError(
                f"{model}: scorer did not create {summary_path}"
            )

        if not scored_path.exists():
            raise RuntimeError(
                f"{model}: scorer did not create {scored_path}"
            )

        summary = json.loads(
            summary_path.read_text(encoding="utf-8")
        )

        scored_rows = read_jsonl(scored_path)

        if len(scored_rows) != EXPECTED_N:
            raise RuntimeError(
                f"{model}: scored file expected {EXPECTED_N} rows, "
                f"found {len(scored_rows)}"
            )

        model_scored[model] = {
            qid(row): row
            for row in scored_rows
        }

        # Technical failure audit
        invalid_n = sum(
            str(row.get("parse_status") or "").lower() != "valid"
            for row in raw_rows
        )

        truncation_n = sum(
            str(row.get("finish_reason") or "").lower() == "length"
            for row in raw_rows
        )

        # Summary values produced by canonical scorer
        accuracy = float(summary["pooled_accuracy"])
        ci_low = float(summary["pooled_wilson_95_low"])
        ci_high = float(summary["pooled_wilson_95_high"])

        row_summary = {
            "model": model,
            "model_class": meta["class"],
            "size_stratum": meta["size_stratum"],
            "n": int(summary["n"]),
            "correct": int(summary["correct"]),
            "accuracy": accuracy,
            "wilson_95_low": ci_low,
            "wilson_95_high": ci_high,
            "macro_dataset_accuracy": safe_float(
                summary.get("macro_dataset_accuracy")
            ),
            "invalid_n": invalid_n,
            "invalid_rate": invalid_n / EXPECTED_N,
            "truncation_n": truncation_n,
            "truncation_rate": truncation_n / EXPECTED_N,
            "latency_median_s": safe_float(
                summary.get("latency_seconds_median")
            ),
            "latency_p90_s": safe_float(
                summary.get("latency_seconds_p90")
            ),
            "tokens_per_second_median": safe_float(
                summary.get(
                    "completion_tokens_per_second_median_end_to_end"
                )
            ),
            "prediction_sha256": sha256_file(prediction_path),
        }

        model_summaries.append(row_summary)

        manifest["models"][model] = {
            "class": meta["class"],
            "size_stratum": meta["size_stratum"],
            "prediction_file": str(prediction_path.relative_to(ROOT)),
            "prediction_sha256": sha256_file(prediction_path),
            "scored_file": str(scored_path.relative_to(ROOT)),
            "summary_file": str(summary_path.relative_to(ROOT)),
        }

    # -------------------------------------------------------------------------
    # Model-level summary CSV
    # -------------------------------------------------------------------------

    model_summaries = sorted(
        model_summaries,
        key=lambda x: x["accuracy"],
        reverse=True,
    )

    summary_csv = ROOT / "data" / "model_summary.csv"

    with summary_csv.open(
        "w",
        encoding="utf-8",
        newline="",
    ) as f:

        writer = csv.DictWriter(
            f,
            fieldnames=list(model_summaries[0].keys()),
        )

        writer.writeheader()
        writer.writerows(model_summaries)

    # -------------------------------------------------------------------------
    # Paired item-by-model analysis matrix
    # -------------------------------------------------------------------------

    matrix_rows: list[dict[str, Any]] = []

    for batch_row in batch_rows:

        item_id = qid(batch_row)

        base: dict[str, Any] = {
            "question_id": item_id,
            "dataset": batch_row.get("dataset"),
            "language": batch_row.get("language"),
            "specialty": batch_row.get("specialty"),
        }

        for model in MODELS:

            scored = model_scored[model].get(item_id)

            if scored is None:
                raise RuntimeError(
                    f"{model}: missing scored result for {item_id}"
                )

            base[model] = int(bool(scored.get("correct")))

        matrix_rows.append(base)

    matrix_path = ROOT / "data" / "item_model_matrix.csv"

    with matrix_path.open(
        "w",
        encoding="utf-8",
        newline="",
    ) as f:

        fields = [
            "question_id",
            "dataset",
            "language",
            "specialty",
        ] + list(MODELS.keys())

        writer = csv.DictWriter(
            f,
            fieldnames=fields,
        )

        writer.writeheader()
        writer.writerows(matrix_rows)

    # -------------------------------------------------------------------------
    # Global Cochran Q across the 7 evaluable models
    # -------------------------------------------------------------------------

    matrix_array = np.array(
        [
            [row[model] for model in MODELS]
            for row in matrix_rows
        ],
        dtype=int,
    )

    q_result = cochrans_q(matrix_array)

    global_q = float(q_result.statistic)
    global_p = float(q_result.pvalue)
    global_df = len(MODELS) - 1

    manifest["global_cochran_q"] = {
        "q": global_q,
        "df": global_df,
        "p": global_p,
    }

    # -------------------------------------------------------------------------
    # Manifest
    # -------------------------------------------------------------------------

    manifest_path = OUTDIR / "analysis_manifest.json"

    manifest_path.write_text(
        json.dumps(
            manifest,
            indent=2,
            ensure_ascii=False,
        )
        + "\n",
        encoding="utf-8",
    )

    # -------------------------------------------------------------------------
    # Publication-oriented Markdown summary
    # -------------------------------------------------------------------------

    md: list[str] = [
        "# Phase 01 — Overall performance",
        "",
        f"- Frozen benchmark: **{EXPECTED_N} items**",
        f"- Initially selected models: **{INITIAL_CANDIDATE_MODELS}**",
        f"- Evaluable comparative models: **{EVALUABLE_MODELS}**",
        f"- Global Cochran Q: **Q={global_q:.2f}, df={global_df}, p={format_p(global_p)}**",
        "",
        "## Technical exclusion",
        "",
        (
            "**OpenBioLLM-8B** was excluded from comparative accuracy analyses "
            "after technical validation demonstrated systematic non-termination / "
            "output-format incompatibility in the local GGUF/llama.cpp environment, "
            "including under Llama-3-compatible native-format validation. "
            "Its previous JSON-only run is therefore not interpreted as medical accuracy."
        ),
        "",
        "## Model-level results",
        "",
        "| Model | Class | Accuracy (95% CI) | Invalid | Truncation | Median latency (s) |",
        "|---|---|---:|---:|---:|---:|",
    ]

    for row in model_summaries:

        latency = (
            "NA"
            if row["latency_median_s"] is None
            else f"{row['latency_median_s']:.3f}"
        )

        md.append(
            f"| {row['model']} | {row['model_class']} | "
            f"{100*row['accuracy']:.2f}% "
            f"({100*row['wilson_95_low']:.2f}–"
            f"{100*row['wilson_95_high']:.2f}%) | "
            f"{row['invalid_n']} "
            f"({100*row['invalid_rate']:.2f}%) | "
            f"{row['truncation_n']} "
            f"({100*row['truncation_rate']:.2f}%) | "
            f"{latency} |"
        )

    md += [
        "",
        "## Primary interpretation policy",
        "",
        "- Invalid/unparseable outputs were counted as incorrect.",
        "- Truncated outputs were retained as observed model behavior.",
        "- No post-hoc answer repair or semantic recovery was applied.",
        "- OpenBioLLM-8B was excluded before comparative re-analysis because of technical validation failure, not because of its observed accuracy.",
        "",
        "## Reproducibility",
        "",
        (
            "Exact SHA-256 hashes for the frozen batch and all seven definitive "
            "prediction files are stored in `analysis_manifest.json`."
        ),
    ]

    summary_md = OUTDIR / "SUMMARY.md"

    summary_md.write_text(
        "\n".join(md) + "\n",
        encoding="utf-8",
    )

    # -------------------------------------------------------------------------
    # Console output
    # -------------------------------------------------------------------------

    print()
    print("PHASE 01 — DEFINITIVE OVERALL PERFORMANCE")
    print("=" * 112)
    print(
        f"Frozen benchmark: {EXPECTED_N} items | "
        f"Initial candidates: {INITIAL_CANDIDATE_MODELS} | "
        f"Evaluable: {EVALUABLE_MODELS}"
    )
    print(
        f"Global Cochran Q = {global_q:.2f}, "
        f"df = {global_df}, "
        f"p = {format_p(global_p)}"
    )
    print()
    print(
        "OpenBioLLM-8B: EXCLUDED FROM COMPARATIVE ACCURACY ANALYSES "
        "(technical validation failure)"
    )
    print()

    for row in model_summaries:

        print(
            f"{row['model'][:35]:35s} "
            f"accuracy={100*row['accuracy']:6.2f}%  "
            f"invalid={100*row['invalid_rate']:6.2f}%  "
            f"trunc={100*row['truncation_rate']:6.2f}%"
        )

    print()
    print(f"Outputs: {OUTDIR}")

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
