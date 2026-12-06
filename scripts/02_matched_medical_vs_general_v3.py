#!/usr/bin/env python3
r"""
02_matched_medical_vs_general_v3.py

Definitive study — Phase 02
Primary matched comparisons between medical-specialized models and their
general-purpose parent / closest architecture comparator.

Primary comparisons:
1) MediPhi-Instruct-3.8B vs Phi-3.5-mini-instruct-3.8B
2) Llama3.1-Aloe-Beta-8B vs Meta-Llama-3.1-8B-Instruct

OpenBioLLM-8B is not part of this phase because it was excluded from
comparative analyses after technical validation failure.

Statistical methods
-------------------
- Paired absolute accuracy difference
- 95% CI by paired nonparametric bootstrap over benchmark items
- Exact McNemar test based on discordant pairs
- Holm correction across the two prespecified primary comparisons

Requires:
    data\item_model_matrix.csv

Run from:
    <repository root>

NO CLI PARAMETERS.

Outputs:
    analysis\02_matched_medical_vs_general\
        matched_comparisons.csv
        SUMMARY.md
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import binomtest
from statsmodels.stats.multitest import multipletests


# =============================================================================
# CONFIGURATION
# =============================================================================

ROOT = Path(__file__).resolve().parents[1]

INPUT_MATRIX = (
    ROOT
    / "data" / "item_model_matrix.csv"
)

OUTDIR = (
    ROOT
    / "analysis"
    / "02_matched_medical_vs_general"
)

BOOTSTRAP_N = 20000
BOOTSTRAP_SEED = 20260906

PRIMARY_COMPARISONS = [
    {
        "medical_model": "MediPhi-Instruct-3.8B",
        "general_model": "Phi-3.5-mini-instruct-3.8B",
        "comparison_label": "MediPhi vs Phi-3.5 mini",
        "match_type": "direct_parent_matched",
    },
    {
        "medical_model": "Llama3.1-Aloe-Beta-8B",
        "general_model": "Meta-Llama-3.1-8B-Instruct",
        "comparison_label": "Aloe vs Llama 3.1 8B",
        "match_type": "architecture_size_matched",
    },
]


# =============================================================================
# STATISTICAL FUNCTIONS
# =============================================================================

def paired_bootstrap_ci(
    medical: np.ndarray,
    general: np.ndarray,
    n_bootstrap: int = BOOTSTRAP_N,
    seed: int = BOOTSTRAP_SEED,
) -> tuple[float, float]:

    if len(medical) != len(general):
        raise ValueError("Paired arrays must have the same length.")

    difference = medical - general
    n = len(difference)

    rng = np.random.default_rng(seed)

    boot = np.empty(n_bootstrap, dtype=float)

    for i in range(n_bootstrap):
        sample_index = rng.integers(
            low=0,
            high=n,
            size=n,
        )

        boot[i] = difference[sample_index].mean()

    low, high = np.quantile(
        boot,
        [0.025, 0.975],
    )

    return float(low), float(high)


def exact_mcnemar(
    medical: np.ndarray,
    general: np.ndarray,
) -> tuple[int, int, int, float]:

    med_only = int(
        np.sum(
            (medical == 1)
            & (general == 0)
        )
    )

    gen_only = int(
        np.sum(
            (medical == 0)
            & (general == 1)
        )
    )

    discordant = med_only + gen_only

    if discordant == 0:
        p_value = 1.0
    else:
        p_value = float(
            binomtest(
                k=min(med_only, gen_only),
                n=discordant,
                p=0.5,
                alternative="two-sided",
            ).pvalue
        )

    return med_only, gen_only, discordant, p_value


def format_p(p: float) -> str:
    if p < 0.001:
        return "<0.001"
    return f"{p:.4f}"


# =============================================================================
# MAIN
# =============================================================================

def main() -> int:

    if not INPUT_MATRIX.exists():
        raise FileNotFoundError(
            "Missing Phase 01 paired matrix:\n"
            f"{INPUT_MATRIX}\n\n"
            "Run 01_overall_performance_v2.py first."
        )

    OUTDIR.mkdir(
        parents=True,
        exist_ok=True,
    )

    df = pd.read_csv(INPUT_MATRIX)

    if len(df) != 2500:
        raise RuntimeError(
            f"Expected 2500 benchmark items, found {len(df)}."
        )

    results: list[dict] = []

    # -------------------------------------------------------------------------
    # Primary matched comparisons
    # -------------------------------------------------------------------------

    for comparison in PRIMARY_COMPARISONS:

        medical_model = comparison["medical_model"]
        general_model = comparison["general_model"]

        for model in (medical_model, general_model):
            if model not in df.columns:
                raise KeyError(
                    f"Model column missing from Phase 01 matrix: {model}"
                )

        medical = (
            df[medical_model]
            .astype(int)
            .to_numpy()
        )

        general = (
            df[general_model]
            .astype(int)
            .to_numpy()
        )

        medical_accuracy = float(
            medical.mean()
        )

        general_accuracy = float(
            general.mean()
        )

        difference = (
            medical_accuracy
            - general_accuracy
        )

        ci_low, ci_high = paired_bootstrap_ci(
            medical,
            general,
        )

        (
            med_only,
            gen_only,
            discordant,
            mcnemar_p,
        ) = exact_mcnemar(
            medical,
            general,
        )

        results.append(
            {
                "comparison_label": comparison["comparison_label"],
                "medical_model": medical_model,
                "general_model": general_model,
                "match_type": comparison["match_type"],
                "n": len(medical),
                "medical_correct": int(medical.sum()),
                "general_correct": int(general.sum()),
                "medical_accuracy": medical_accuracy,
                "general_accuracy": general_accuracy,
                "absolute_difference": difference,
                "paired_bootstrap_95_low": ci_low,
                "paired_bootstrap_95_high": ci_high,
                "medical_correct_general_wrong": med_only,
                "medical_wrong_general_correct": gen_only,
                "discordant_n": discordant,
                "mcnemar_exact_p": mcnemar_p,
            }
        )

    # -------------------------------------------------------------------------
    # Holm correction across the TWO prespecified primary comparisons only
    # -------------------------------------------------------------------------

    raw_p_values = [
        row["mcnemar_exact_p"]
        for row in results
    ]

    reject, adjusted_p, _, _ = multipletests(
        raw_p_values,
        alpha=0.05,
        method="holm",
    )

    for row, padj, significant in zip(
        results,
        adjusted_p,
        reject,
    ):
        row["holm_adjusted_p"] = float(padj)
        row["holm_significant_0_05"] = bool(significant)

    # -------------------------------------------------------------------------
    # Save machine-readable results
    # -------------------------------------------------------------------------

    output_df = pd.DataFrame(results)

    output_df.to_csv(
        OUTDIR / "matched_comparisons.csv",
        index=False,
    )

    # -------------------------------------------------------------------------
    # Human-readable summary
    # -------------------------------------------------------------------------

    md: list[str] = [
        "# Phase 02 — Primary matched medical vs general comparisons",
        "",
        "- Frozen benchmark: **2500 paired items**",
        "- Prespecified primary comparisons: **2**",
        "- Multiplicity control: **Holm correction across the two primary comparisons**",
        "",
    ]

    for row in results:

        md += [
            f"## {row['comparison_label']}",
            "",
            f"- Medical model: **{row['medical_model']}**",
            f"- General comparator: **{row['general_model']}**",
            f"- Match type: `{row['match_type']}`",
            (
                f"- Accuracy: **{100*row['medical_accuracy']:.2f}% vs "
                f"{100*row['general_accuracy']:.2f}%**"
            ),
            (
                f"- Paired absolute difference: "
                f"**{100*row['absolute_difference']:+.2f} pp** "
                f"(bootstrap 95% CI "
                f"{100*row['paired_bootstrap_95_low']:+.2f} to "
                f"{100*row['paired_bootstrap_95_high']:+.2f})"
            ),
            (
                f"- Discordant pairs: medical-only correct="
                f"**{row['medical_correct_general_wrong']}**; "
                f"general-only correct="
                f"**{row['medical_wrong_general_correct']}**"
            ),
            (
                f"- Exact McNemar p: "
                f"**{format_p(row['mcnemar_exact_p'])}**"
            ),
            (
                f"- Holm-adjusted p: "
                f"**{format_p(row['holm_adjusted_p'])}**"
            ),
            (
                f"- Significant after Holm correction: "
                f"**{'yes' if row['holm_significant_0_05'] else 'no'}**"
            ),
            "",
        ]

    md += [
        "## Interpretation rule",
        "",
        (
            "These two comparisons constitute the complete prespecified matched "
            "medical-vs-general primary comparison family. No additional model "
            "pairs are included in the Holm adjustment."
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
    print("PHASE 02 — PRIMARY MATCHED MEDICAL VS GENERAL COMPARISONS")
    print("=" * 100)

    for row in results:

        print()
        print(row["comparison_label"])
        print("-" * len(row["comparison_label"]))

        print(
            f"Accuracy: "
            f"{100*row['medical_accuracy']:.2f}% vs "
            f"{100*row['general_accuracy']:.2f}%"
        )

        print(
            f"Paired difference: "
            f"{100*row['absolute_difference']:+.2f} pp "
            f"(95% CI "
            f"{100*row['paired_bootstrap_95_low']:+.2f} to "
            f"{100*row['paired_bootstrap_95_high']:+.2f})"
        )

        print(
            f"Discordant: "
            f"medical-only={row['medical_correct_general_wrong']}, "
            f"general-only={row['medical_wrong_general_correct']}"
        )

        print(
            f"Exact McNemar p={format_p(row['mcnemar_exact_p'])}; "
            f"Holm p={format_p(row['holm_adjusted_p'])}"
        )

    print()
    print(f"Outputs: {OUTDIR}")

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
