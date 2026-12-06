#!/usr/bin/env python3
from __future__ import annotations

from pathlib import Path
import pandas as pd
from statsmodels.stats.contingency_tables import cochrans_q
from statsmodels.stats.multitest import multipletests

ROOT = Path(__file__).resolve().parents[1]
INPUT_MATRIX = ROOT / "data" / "item_model_matrix.csv"
OUTDIR = ROOT / "analysis" / "04_dataset_specific_performance"

MODELS = [
    "MediPhi-Instruct-3.8B",
    "Phi-3.5-mini-instruct-3.8B",
    "Llama3.1-Aloe-Beta-8B",
    "Meta-Llama-3.1-8B-Instruct",
    "MedGemma-27B-Text-IT",
    "Muse-Glimmer-30B",
    "Qwen3.8-27B",
]

EXPECTED_DATASETS = [
    "medqa",
    "medmcqa",
    "pubmedqa",
    "medcalc_bench",
    "medexpqa",
    "mmlu",
]

def format_p(p: float) -> str:
    return "<0.001" if p < 0.001 else f"{p:.4f}"

def main() -> int:
    if not INPUT_MATRIX.exists():
        raise FileNotFoundError(
            f"Missing Phase 01 paired matrix:\n{INPUT_MATRIX}\n"
            "Run 01_overall_performance_v2.py first."
        )

    OUTDIR.mkdir(parents=True, exist_ok=True)
    df = pd.read_csv(INPUT_MATRIX)

    if len(df) != 2500:
        raise RuntimeError(f"Expected 2500 benchmark items, found {len(df)}.")

    for model in MODELS:
        if model not in df.columns:
            raise KeyError(f"Missing model column in Phase 01 matrix: {model}")

    if "OpenBioLLM-8B" in df.columns:
        raise RuntimeError(
            "OpenBioLLM-8B is present in the paired matrix. "
            "Use the definitive Phase 01 v2 output."
        )

    observed = set(df["dataset"].astype(str))
    missing = [ds for ds in EXPECTED_DATASETS if ds not in observed]
    if missing:
        raise RuntimeError(
            "Expected datasets missing from paired matrix: " + ", ".join(missing)
        )

    counts = df.groupby("dataset").size().rename("n").reset_index()
    accuracy = df.groupby("dataset")[MODELS].mean().reset_index()
    accuracy = counts.merge(accuracy, on="dataset", how="left")
    accuracy.to_csv(ROOT / "data" / "accuracy_by_dataset.csv", index=False)

    tests = []
    for ds in EXPECTED_DATASETS:
        subset = df[df["dataset"] == ds]
        result = cochrans_q(subset[MODELS].astype(int).to_numpy())
        tests.append({
            "dataset": ds,
            "n": len(subset),
            "cochran_q": float(result.statistic),
            "df": len(MODELS) - 1,
            "p": float(result.pvalue),
        })

    reject, padj, _, _ = multipletests(
        [r["p"] for r in tests],
        alpha=0.05,
        method="holm",
    )
    for r, adj, sig in zip(tests, padj, reject):
        r["holm_adjusted_p"] = float(adj)
        r["holm_significant_0_05"] = bool(sig)

    pd.DataFrame(tests).to_csv(
        OUTDIR / "cochran_q_by_dataset.csv", index=False
    )

    medexp = df[df["dataset"] == "medexpqa"].copy()
    lang_rows = []
    for language_name, subset in medexp.groupby("language"):
        row = {"language": language_name, "n": len(subset)}
        for model in MODELS:
            row[model] = float(subset[model].astype(int).mean())
        lang_rows.append(row)

    lang_df = pd.DataFrame(lang_rows)
    lang_df.to_csv(OUTDIR / "medexpqa_by_language.csv", index=False)

    md = [
        "# Phase 04 — Dataset-specific performance",
        "",
        "- Evaluable models: **7**",
        "- Datasets: **6**",
        "- Dataset-level multiplicity control: **Holm correction across six Cochran Q tests**",
        "",
        "## Accuracy by dataset",
        "",
    ]

    for ds in EXPECTED_DATASETS:
        row = accuracy[accuracy["dataset"] == ds].iloc[0]
        best_model = max(MODELS, key=lambda m: row[m])
        md.append(
            f"- **{ds}** (n={int(row['n'])}): best model **{best_model}**, "
            f"accuracy **{100*row[best_model]:.2f}%**"
        )

    md += ["", "## Global model heterogeneity within dataset", ""]
    for r in tests:
        md.append(
            f"- **{r['dataset']}**: Q={r['cochran_q']:.2f}, df={r['df']}, "
            f"p={format_p(r['p'])}, Holm-adjusted p={format_p(r['holm_adjusted_p'])}"
        )

    md += ["", "## MedExpQA language-stratified exploratory analysis", ""]
    for _, row in lang_df.iterrows():
        best_model = max(MODELS, key=lambda m: row[m])
        md.append(
            f"- **{row['language']}** (n={int(row['n'])}): best model "
            f"**{best_model}**, accuracy **{100*row[best_model]:.2f}%**"
        )

    md += [
        "",
        "## Interpretation rule",
        "",
        "Dataset-specific analyses are secondary. Cochran Q tests assess whether "
        "the seven models differ globally within each dataset; they do not identify "
        "which specific pairs differ. Pairwise dataset-specific testing is not "
        "performed here to avoid unnecessary multiplicity.",
    ]

    (OUTDIR / "SUMMARY.md").write_text(
        "\n".join(md) + "\n",
        encoding="utf-8",
    )

    print()
    print("PHASE 04 — DATASET-SPECIFIC PERFORMANCE")
    print("=" * 100)
    for ds in EXPECTED_DATASETS:
        row = accuracy[accuracy["dataset"] == ds].iloc[0]
        print()
        print(f"{ds} (n={int(row['n'])})")
        for model in sorted(MODELS, key=lambda m: row[m], reverse=True):
            print(f"  {model[:35]:35s} {100*row[model]:6.2f}%")
        tr = next(x for x in tests if x["dataset"] == ds)
        print(
            f"  Cochran Q={tr['cochran_q']:.2f}, "
            f"p={format_p(tr['p'])}, Holm p={format_p(tr['holm_adjusted_p'])}"
        )

    print()
    print("MedExpQA by language")
    print("-" * 30)
    for _, row in lang_df.iterrows():
        print(f"{row['language']} (n={int(row['n'])})")
        for model in sorted(MODELS, key=lambda m: row[m], reverse=True):
            print(f"  {model[:35]:35s} {100*row[model]:6.2f}%")

    print()
    print(f"Outputs: {OUTDIR}")
    return 0

if __name__ == "__main__":
    raise SystemExit(main())
