#!/usr/bin/env python3
from __future__ import annotations

import json
from pathlib import Path
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
STUDY_RESULTS = ROOT / "study_results"
OUTDIR = ROOT / "analysis" / "06_reliability_compliance"
EXPECTED_N = 2500

MODELS = {
    "MediPhi-Instruct-3.8B": STUDY_RESULTS / "mediphi-instruct-3.8b-q4km-study-2500-v1.jsonl",
    "Phi-3.5-mini-instruct-3.8B": STUDY_RESULTS / "phi-3.5-mini-instruct-q4km-study-2500-v1.jsonl",
    "Llama3.1-Aloe-Beta-8B": STUDY_RESULTS / "aloe-beta-8b-q4km-study-2500-v1.jsonl",
    "Meta-Llama-3.1-8B-Instruct": STUDY_RESULTS / "llama-3.1-8b-instruct-q4km-study-2500-v1.jsonl",
    "MedGemma-27B-Text-IT": STUDY_RESULTS / "medgemma-27b-text-it-q4km-study-2500-v1.jsonl",
    "Muse-Glimmer-30B": STUDY_RESULTS / "muse-glimmer-30b-q4km-study-2500-v1.jsonl",
    "Qwen3.8-27B": STUDY_RESULTS / "qwen3.8-27b-q4km-study-2500-v1.jsonl",
}

def read_jsonl(path: Path) -> list[dict]:
    rows = []
    with path.open("r", encoding="utf-8-sig") as f:
        for i, line in enumerate(f, 1):
            if not line.strip():
                continue
            obj = json.loads(line)
            if not isinstance(obj, dict):
                raise RuntimeError(f"{path}, line {i}: JSON object expected")
            rows.append(obj)
    return rows

def main() -> int:
    OUTDIR.mkdir(parents=True, exist_ok=True)

    summary_rows = []
    dataset_rows = []

    for model, path in MODELS.items():
        if not path.exists():
            raise FileNotFoundError(f"Missing definitive result for {model}:\n{path}")

        rows = read_jsonl(path)
        if len(rows) != EXPECTED_N:
            raise RuntimeError(f"{model}: expected {EXPECTED_N} rows, found {len(rows)}")

        valid = [
            str(r.get("parse_status") or "").lower() == "valid"
            for r in rows
        ]
        trunc = [
            str(r.get("finish_reason") or "").lower() == "length"
            for r in rows
        ]

        valid_n = sum(valid)
        invalid_n = EXPECTED_N - valid_n
        trunc_n = sum(trunc)
        invalid_with_trunc = sum((not v) and t for v, t in zip(valid, trunc))
        nontrunc_invalid = sum((not v) and (not t) for v, t in zip(valid, trunc))
        valid_despite_trunc = sum(v and t for v, t in zip(valid, trunc))

        summary_rows.append({
            "model": model,
            "n": EXPECTED_N,
            "valid_n": valid_n,
            "valid_rate": valid_n / EXPECTED_N,
            "invalid_n": invalid_n,
            "invalid_rate": invalid_n / EXPECTED_N,
            "truncation_n": trunc_n,
            "truncation_rate": trunc_n / EXPECTED_N,
            "invalid_with_truncation_n": invalid_with_trunc,
            "invalid_with_truncation_rate": invalid_with_trunc / EXPECTED_N,
            "nontruncation_invalid_n": nontrunc_invalid,
            "nontruncation_invalid_rate": nontrunc_invalid / EXPECTED_N,
            "valid_despite_truncation_n": valid_despite_trunc,
            "valid_despite_truncation_rate": valid_despite_trunc / EXPECTED_N,
        })

        frame = pd.DataFrame(rows)
        if "dataset" not in frame.columns:
            raise RuntimeError(f"{model}: dataset field missing from raw results")

        for ds, g in frame.groupby("dataset"):
            ps = g["parse_status"].fillna("").astype(str).str.lower()
            fr = g["finish_reason"].fillna("").astype(str).str.lower()
            inv = ps != "valid"
            tr = fr == "length"

            dataset_rows.append({
                "model": model,
                "dataset": ds,
                "n": len(g),
                "invalid_n": int(inv.sum()),
                "invalid_rate": float(inv.mean()),
                "truncation_n": int(tr.sum()),
                "truncation_rate": float(tr.mean()),
                "nontruncation_invalid_n": int((inv & ~tr).sum()),
                "nontruncation_invalid_rate": float((inv & ~tr).mean()),
            })

    summary_df = pd.DataFrame(summary_rows).sort_values(
        ["invalid_rate", "truncation_rate"], ascending=[True, True]
    )
    summary_df.to_csv(OUTDIR / "reliability_summary.csv", index=False)
    pd.DataFrame(dataset_rows).to_csv(
        OUTDIR / "reliability_by_dataset.csv", index=False
    )

    md = [
        "# Phase 06 — Reliability and instruction compliance",
        "",
        "- Evaluable models: **7**",
        "- Benchmark items per model: **2500**",
        "",
        "## Overall technical reliability",
        "",
        "| Model | Valid | Invalid | Truncation | Non-truncation invalid |",
        "|---|---:|---:|---:|---:|",
    ]

    for _, r in summary_df.iterrows():
        md.append(
            f"| {r['model']} | "
            f"{int(r['valid_n'])} ({100*r['valid_rate']:.2f}%) | "
            f"{int(r['invalid_n'])} ({100*r['invalid_rate']:.2f}%) | "
            f"{int(r['truncation_n'])} ({100*r['truncation_rate']:.2f}%) | "
            f"{int(r['nontruncation_invalid_n'])} "
            f"({100*r['nontruncation_invalid_rate']:.2f}%) |"
        )

    md += [
        "",
        "## Interpretation rule",
        "",
        "Invalid outputs are separated according to whether they occurred with "
        "token-limit termination (`finish_reason=length`) or despite normal termination. "
        "The latter category is interpreted primarily as instruction-compliance / "
        "output-format failure rather than truncation.",
        "",
        "This phase is descriptive and does not introduce additional hypothesis tests. "
        "Technical reliability is interpreted separately from medical accuracy.",
    ]

    (OUTDIR / "SUMMARY.md").write_text(
        "\n".join(md) + "\n", encoding="utf-8"
    )

    print()
    print("PHASE 06 — RELIABILITY AND INSTRUCTION COMPLIANCE")
    print("=" * 108)
    for _, r in summary_df.iterrows():
        print(
            f"{r['model'][:35]:35s} "
            f"valid={100*r['valid_rate']:6.2f}% | "
            f"invalid={100*r['invalid_rate']:6.2f}% | "
            f"trunc={100*r['truncation_rate']:6.2f}% | "
            f"nontrunc_invalid={100*r['nontruncation_invalid_rate']:6.2f}%"
        )

    print()
    print(f"Outputs: {OUTDIR}")
    return 0

if __name__ == "__main__":
    raise SystemExit(main())
