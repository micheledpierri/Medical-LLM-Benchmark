#!/usr/bin/env python3
r"""
03_overall_medical_vs_general_v2.py

Definitive study — Phase 03
Overall comparison of medical-specialized vs general-purpose models
after exclusion of OpenBioLLM-8B for technical validation failure.

Evaluable models:
Medical (n=3)
    - MediPhi-Instruct-3.8B
    - Llama3.1-Aloe-Beta-8B
    - MedGemma-27B-Text-IT

General-purpose (n=4)
    - Phi-3.5-mini-instruct-3.8B
    - Meta-Llama-3.1-8B-Instruct
    - Muse-Glimmer-30B
    - Qwen3.8-27B

Primary group-level inference
-----------------------------
Exact permutation test treating MODELS as the inferential units.

Because only 7 evaluable models are available, all possible allocations of
3 of 7 models to the "medical" group are enumerated. The test statistic is
the difference in mean model accuracy:

    mean(medical accuracy) - mean(general accuracy)

A two-sided exact permutation p value is reported.

Complementary descriptive estimate
----------------------------------
For each benchmark item, the mean proportion of correct responses is computed
separately across the 3 medical models and 4 general models. Their paired
difference is summarized across the 2,500 fixed benchmark questions.

A nonparametric cluster bootstrap over questions provides a 95% CI for this
descriptive item-level contrast. This is NOT used as a replacement for the
model-level inferential test.

Requires:
    data\model_summary.csv
    data\item_model_matrix.csv

Run from:
    <repository root>

NO CLI PARAMETERS.

Outputs:
    analysis\03_overall_medical_vs_general\
        overall_group_comparison.csv
        permutation_distribution.csv
        SUMMARY.md
"""

from __future__ import annotations

import itertools
from pathlib import Path

import numpy as np
import pandas as pd


# =============================================================================
# CONFIGURATION
# =============================================================================

ROOT = Path(__file__).resolve().parents[1]

SUMMARY_FILE = (
    ROOT
    / "data" / "model_summary.csv"
)

MATRIX_FILE = (
    ROOT
    / "data" / "item_model_matrix.csv"
)

OUTDIR = (
    ROOT
    / "analysis"
    / "03_overall_medical_vs_general"
)

BOOTSTRAP_N = 20000
BOOTSTRAP_SEED = 20260906

MEDICAL_MODELS = [
    "MediPhi-Instruct-3.8B",
    "Llama3.1-Aloe-Beta-8B",
    "MedGemma-27B-Text-IT",
]

GENERAL_MODELS = [
    "Phi-3.5-mini-instruct-3.8B",
    "Meta-Llama-3.1-8B-Instruct",
    "Muse-Glimmer-30B",
    "Qwen3.8-27B",
]


# =============================================================================
# HELPERS
# =============================================================================

def format_p(p: float) -> str:
    if p < 0.001:
        return "<0.001"
    return f"{p:.4f}"


def cluster_bootstrap_ci(
    differences: np.ndarray,
    n_bootstrap: int = BOOTSTRAP_N,
    seed: int = BOOTSTRAP_SEED,
) -> tuple[float, float]:

    n = len(differences)

    rng = np.random.default_rng(seed)

    boot = np.empty(
        n_bootstrap,
        dtype=float,
    )

    for i in range(n_bootstrap):
        index = rng.integers(
            low=0,
            high=n,
            size=n,
        )

        boot[i] = differences[index].mean()

    low, high = np.quantile(
        boot,
        [0.025, 0.975],
    )

    return float(low), float(high)


# =============================================================================
# MAIN
# =============================================================================

def main() -> int:

    if not SUMMARY_FILE.exists():
        raise FileNotFoundError(
            "Missing Phase 01 model summary:\n"
            f"{SUMMARY_FILE}"
        )

    if not MATRIX_FILE.exists():
        raise FileNotFoundError(
            "Missing Phase 01 paired matrix:\n"
            f"{MATRIX_FILE}"
        )

    OUTDIR.mkdir(
        parents=True,
        exist_ok=True,
    )

    summary = pd.read_csv(SUMMARY_FILE)
    matrix = pd.read_csv(MATRIX_FILE)

    if len(matrix) != 2500:
        raise RuntimeError(
            f"Expected 2500 benchmark items, found {len(matrix)}."
        )

    expected_models = (
        MEDICAL_MODELS
        + GENERAL_MODELS
    )

    # -------------------------------------------------------------------------
    # Validate model presence
    # -------------------------------------------------------------------------

    summary_models = set(
        summary["model"].astype(str)
    )

    for model in expected_models:
        if model not in summary_models:
            raise KeyError(
                f"Model missing from Phase 01 summary: {model}"
            )

        if model not in matrix.columns:
            raise KeyError(
                f"Model missing from Phase 01 paired matrix: {model}"
            )

    # Ensure excluded OpenBioLLM is absent from the definitive paired matrix.
    if "OpenBioLLM-8B" in matrix.columns:
        raise RuntimeError(
            "OpenBioLLM-8B is present in the Phase 01 paired matrix. "
            "The definitive Phase 01 v2 matrix should contain only the "
            "7 evaluable models."
        )

    # -------------------------------------------------------------------------
    # Model-level accuracies
    # -------------------------------------------------------------------------

    accuracy_map = dict(
        zip(
            summary["model"],
            summary["accuracy"],
        )
    )

    medical_accuracies = np.array(
        [
            float(accuracy_map[model])
            for model in MEDICAL_MODELS
        ],
        dtype=float,
    )

    general_accuracies = np.array(
        [
            float(accuracy_map[model])
            for model in GENERAL_MODELS
        ],
        dtype=float,
    )

    mean_medical = float(
        medical_accuracies.mean()
    )

    mean_general = float(
        general_accuracies.mean()
    )

    observed_model_difference = (
        mean_medical
        - mean_general
    )

    # -------------------------------------------------------------------------
    # Exact model-label permutation test
    # -------------------------------------------------------------------------

    all_models = (
        MEDICAL_MODELS
        + GENERAL_MODELS
    )

    all_accuracies = np.array(
        [
            float(accuracy_map[model])
            for model in all_models
        ],
        dtype=float,
    )

    permutation_rows: list[dict] = []

    for medical_index_tuple in itertools.combinations(
        range(len(all_models)),
        len(MEDICAL_MODELS),
    ):

        medical_index = set(
            medical_index_tuple
        )

        general_index = [
            i
            for i in range(len(all_models))
            if i not in medical_index
        ]

        perm_medical_mean = float(
            np.mean(
                [
                    all_accuracies[i]
                    for i in medical_index
                ]
            )
        )

        perm_general_mean = float(
            np.mean(
                [
                    all_accuracies[i]
                    for i in general_index
                ]
            )
        )

        perm_difference = (
            perm_medical_mean
            - perm_general_mean
        )

        perm_medical_models = [
            all_models[i]
            for i in sorted(medical_index)
        ]

        permutation_rows.append(
            {
                "medical_assignment": " | ".join(
                    perm_medical_models
                ),
                "medical_mean_accuracy": perm_medical_mean,
                "general_mean_accuracy": perm_general_mean,
                "difference_medical_minus_general": perm_difference,
            }
        )

    permutation_df = pd.DataFrame(
        permutation_rows
    )

    total_permutations = len(
        permutation_df
    )

    extreme = int(
        np.sum(
            np.abs(
                permutation_df[
                    "difference_medical_minus_general"
                ].to_numpy()
            )
            >= abs(
                observed_model_difference
            )
            - 1e-15
        )
    )

    exact_permutation_p = (
        extreme
        / total_permutations
    )

    permutation_df.to_csv(
        OUTDIR / "permutation_distribution.csv",
        index=False,
    )

    # -------------------------------------------------------------------------
    # Item-level paired descriptive estimate
    # -------------------------------------------------------------------------

    medical_item_fraction = (
        matrix[MEDICAL_MODELS]
        .astype(int)
        .mean(axis=1)
        .to_numpy()
    )

    general_item_fraction = (
        matrix[GENERAL_MODELS]
        .astype(int)
        .mean(axis=1)
        .to_numpy()
    )

    item_difference = (
        medical_item_fraction
        - general_item_fraction
    )

    item_level_difference = float(
        item_difference.mean()
    )

    ci_low, ci_high = cluster_bootstrap_ci(
        item_difference
    )

    # -------------------------------------------------------------------------
    # Save machine-readable summary
    # -------------------------------------------------------------------------

    output_row = {
        "medical_models_n": len(MEDICAL_MODELS),
        "general_models_n": len(GENERAL_MODELS),
        "mean_model_accuracy_medical": mean_medical,
        "mean_model_accuracy_general": mean_general,
        "model_level_difference_medical_minus_general": observed_model_difference,
        "exact_model_label_permutation_p": exact_permutation_p,
        "exact_permutation_total_assignments": total_permutations,
        "exact_permutation_extreme_assignments": extreme,
        "question_level_mean_medical_correct_fraction": float(
            medical_item_fraction.mean()
        ),
        "question_level_mean_general_correct_fraction": float(
            general_item_fraction.mean()
        ),
        "question_level_difference_medical_minus_general": item_level_difference,
        "question_cluster_bootstrap_95_low": ci_low,
        "question_cluster_bootstrap_95_high": ci_high,
    }

    pd.DataFrame(
        [output_row]
    ).to_csv(
        OUTDIR / "overall_group_comparison.csv",
        index=False,
    )

    # -------------------------------------------------------------------------
    # Publication-oriented Markdown summary
    # -------------------------------------------------------------------------

    md: list[str] = [
        "# Phase 03 — Overall medical vs general comparison",
        "",
        "## Model-level comparison",
        "",
        f"- Evaluable medical-specialized models: **{len(MEDICAL_MODELS)}**",
        f"- Evaluable general-purpose models: **{len(GENERAL_MODELS)}**",
        (
            f"- Mean model accuracy, medical: "
            f"**{100*mean_medical:.2f}%**"
        ),
        (
            f"- Mean model accuracy, general: "
            f"**{100*mean_general:.2f}%**"
        ),
        (
            f"- Model-level difference (medical − general): "
            f"**{100*observed_model_difference:+.2f} pp**"
        ),
        (
            f"- Exact model-label permutation test: "
            f"**p={format_p(exact_permutation_p)}**"
        ),
        (
            f"- Exact permutation space: "
            f"**{total_permutations} assignments** "
            f"({extreme} at least as extreme as observed)"
        ),
        "",
        "## Question-level paired descriptive estimate",
        "",
        (
            f"- Mean medical correct fraction per item: "
            f"**{100*medical_item_fraction.mean():.2f}%**"
        ),
        (
            f"- Mean general correct fraction per item: "
            f"**{100*general_item_fraction.mean():.2f}%**"
        ),
        (
            f"- Difference: "
            f"**{100*item_level_difference:+.2f} pp**"
        ),
        (
            f"- Cluster bootstrap 95% CI: "
            f"**{100*ci_low:+.2f} to {100*ci_high:+.2f} pp**"
        ),
        "",
        "## Interpretation rule",
        "",
        (
            "The exact permutation test treats models as the inferential units "
            "and is the primary group-level inference. The question-level paired "
            "estimate describes the mean difference across the fixed benchmark "
            "items and is complementary rather than a substitute for model-level inference."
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
    print("PHASE 03 — OVERALL MEDICAL VS GENERAL")
    print("=" * 88)
    print(
        f"Medical models: {len(MEDICAL_MODELS)} | "
        f"General models: {len(GENERAL_MODELS)}"
    )
    print()
    print(
        f"Mean model accuracy: "
        f"medical={100*mean_medical:.2f}% | "
        f"general={100*mean_general:.2f}%"
    )
    print(
        f"Difference: "
        f"{100*observed_model_difference:+.2f} pp"
    )
    print(
        f"Exact model-label permutation p="
        f"{format_p(exact_permutation_p)} "
        f"({extreme}/{total_permutations} assignments)"
    )
    print()
    print(
        f"Item-level paired difference: "
        f"{100*item_level_difference:+.2f} pp "
        f"(95% CI "
        f"{100*ci_low:+.2f} to "
        f"{100*ci_high:+.2f})"
    )
    print()
    print(f"Outputs: {OUTDIR}")

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
