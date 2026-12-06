#!/usr/bin/env python3
r"""
09_dataset_scale_consistency_v1.py

Definitive study — Phase 09
Dataset-level consistency of the association between model scale and accuracy.

Scientific question
-------------------
Does the association between audited text-LM scale and medical benchmark accuracy
persist across the six benchmark datasets?

Design
------
Exploratory, model-level analysis.
Inferential unit = MODEL (n=7), not benchmark item.

For each dataset:
- Spearman correlation between audited text-LM parameter count and model accuracy
- exact two-sided permutation p-value (7! = 5040 permutations)
- simple OLS: accuracy ~ log10(text-LM parameter count)
- R²
- slope in percentage points per +1 log10(parameter billions)

No specialization term is included here: this phase is intentionally limited to
testing the consistency of the previously observed scale-performance association
across datasets.

Requires
--------
data\accuracy_by_dataset.csv
analysis\08_scale_vs_specialization\parameter_architecture_audit.csv

Run from
--------
<repository root>

NO CLI PARAMETERS.

Outputs
-------
analysis\09_dataset_scale_consistency\
    dataset_scale_results.csv
    SUMMARY.md
"""

from __future__ import annotations

import itertools
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats
import statsmodels.api as sm


ROOT = Path(__file__).resolve().parents[1]
P04 = ROOT / "data" / "accuracy_by_dataset.csv"
P08_AUDIT = ROOT / "analysis" / "08_scale_vs_specialization" / "parameter_architecture_audit.csv"
OUTDIR = ROOT / "analysis" / "09_dataset_scale_consistency"

DATASET_LABELS = {
    "medqa": "MedQA",
    "medmcqa": "MedMCQA",
    "pubmedqa": "PubMedQA",
    "medcalc_bench": "MedCalc-Bench",
    "medexpqa": "MedExpQA",
    "mmlu": "MMLU medical",
}

EXPECTED_MODELS = 7


def exact_spearman_p(x: np.ndarray, y: np.ndarray) -> tuple[float, int]:
    observed = stats.spearmanr(x, y).statistic
    extreme = 0
    total = 0
    tol = 1e-12

    for perm in itertools.permutations(y.tolist()):
        s = stats.spearmanr(x, np.asarray(perm, dtype=float)).statistic
        if abs(s) >= abs(observed) - tol:
            extreme += 1
        total += 1

    return extreme / total, total


def fmt_p(p: float) -> str:
    return "<0.001" if p < 0.001 else f"{p:.4f}"


def main() -> int:
    if not P04.exists():
        raise FileNotFoundError(f"Missing Phase 04 file:\n{P04}")
    if not P08_AUDIT.exists():
        raise FileNotFoundError(f"Missing Phase 08 audit file:\n{P08_AUDIT}")

    OUTDIR.mkdir(parents=True, exist_ok=True)

    perf = pd.read_csv(P04)
    audit = pd.read_csv(P08_AUDIT)

    if "primary_text_parameters_b" not in audit.columns:
        raise RuntimeError(
            "parameter_architecture_audit.csv does not contain "
            "'primary_text_parameters_b'. Run audited Phase 08 v3 first."
        )

    scale_map = dict(
        zip(
            audit["model"],
            audit["primary_text_parameters_b"].astype(float),
        )
    )

    model_cols = [c for c in perf.columns if c in scale_map]

    if len(model_cols) != EXPECTED_MODELS:
        raise RuntimeError(
            f"Expected {EXPECTED_MODELS} model columns in Phase 04, "
            f"found {len(model_cols)}: {model_cols}"
        )

    rows = []

    for _, r in perf.iterrows():
        dataset = str(r["dataset"])

        sizes = np.array(
            [scale_map[m] for m in model_cols],
            dtype=float,
        )

        accuracies = np.array(
            [float(r[m]) for m in model_cols],
            dtype=float,
        )

        rho = stats.spearmanr(
            sizes,
            accuracies,
        ).statistic

        exact_p, n_perm = exact_spearman_p(
            sizes,
            accuracies,
        )

        log_size = np.log10(
            sizes
        )

        X = sm.add_constant(
            pd.DataFrame(
                {"log10_size": log_size}
            ),
            has_constant="add",
        )

        fit = sm.OLS(
            accuracies,
            X,
        ).fit()

        rows.append(
            {
                "dataset": dataset,
                "dataset_label": DATASET_LABELS.get(dataset, dataset),
                "n_items": int(r["n"]),
                "n_models": EXPECTED_MODELS,
                "spearman_rho": float(rho),
                "spearman_exact_permutation_p": float(exact_p),
                "n_permutations": n_perm,
                "size_only_r_squared": float(fit.rsquared),
                "size_only_adjusted_r_squared": float(fit.rsquared_adj),
                "size_only_slope_accuracy_fraction": float(
                    fit.params["log10_size"]
                ),
                "size_only_slope_pp_per_log10_b": float(
                    100 * fit.params["log10_size"]
                ),
                "size_only_intercept": float(
                    fit.params["const"]
                ),
            }
        )

    results = pd.DataFrame(rows)

    order = list(DATASET_LABELS.keys())
    results["_order"] = results["dataset"].map(
        {d: i for i, d in enumerate(order)}
    )
    results = (
        results.sort_values("_order")
        .drop(columns="_order")
        .reset_index(drop=True)
    )

    results.to_csv(
        OUTDIR / "dataset_scale_results.csv",
        index=False,
    )

    md = [
        "# Phase 09 — Dataset-level consistency of the scale effect",
        "",
        "This exploratory analysis uses the **model as the inferential unit (n=7)**.",
        "For each dataset, model accuracy was related to the audited text-LM parameter count from Phase 08.",
        "",
        "## Dataset-level results",
        "",
        "| Dataset | N items | Spearman rho | Exact p | Size-only R² | Slope, pp per +1 log10(B) |",
        "|---|---:|---:|---:|---:|---:|",
    ]

    for _, row in results.iterrows():
        md.append(
            f"| {row['dataset_label']} | "
            f"{int(row['n_items'])} | "
            f"{row['spearman_rho']:.3f} | "
            f"{fmt_p(row['spearman_exact_permutation_p'])} | "
            f"{row['size_only_r_squared']:.3f} | "
            f"{row['size_only_slope_pp_per_log10_b']:.2f} |"
        )

    md += [
        "",
        "## Interpretation rule",
        "",
        (
            "This phase evaluates whether the scale-performance association observed "
            "overall is consistent across different medical benchmark tasks."
        ),
        (
            "A broadly positive association across datasets would support a cross-task "
            "scale effect rather than one confined to a single benchmark family."
        ),
        (
            "Differences in association strength across datasets should be interpreted "
            "as task heterogeneity. They do not directly demonstrate or exclude training-data "
            "contamination or benchmark exposure."
        ),
    ]

    (OUTDIR / "SUMMARY.md").write_text(
        "\n".join(md) + "\n",
        encoding="utf-8",
    )

    print()
    print("PHASE 09 — DATASET-LEVEL CONSISTENCY OF SCALE EFFECT")
    print("=" * 86)

    for _, row in results.iterrows():
        print(
            f"{row['dataset_label'][:18]:18s} "
            f"rho={row['spearman_rho']:+.3f} | "
            f"exact p={row['spearman_exact_permutation_p']:.4f} | "
            f"R2={row['size_only_r_squared']:.3f} | "
            f"slope={row['size_only_slope_pp_per_log10_b']:+.2f} pp"
        )

    print()
    print(f"Outputs: {OUTDIR}")

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
