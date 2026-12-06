#!/usr/bin/env python3
r"""
05_specialization_by_size_v2.py

Definitive study — Phase 05
Medical specialization by model-size stratum.

Purpose
-------
Describe whether the performance difference between medical-specialized and
general-purpose models changes across approximate model-size strata.

Strata
------
~4B:
    MediPhi-Instruct-3.8B
    Phi-3.5-mini-instruct-3.8B

~8B:
    Llama3.1-Aloe-Beta-8B
    Meta-Llama-3.1-8B-Instruct

~27–30B:
    MedGemma-27B-Text-IT
    Muse-Glimmer-30B
    Qwen3.8-27B

This phase is intentionally descriptive. Formal matched inference for the 4B
and 8B comparisons is already provided in Phase 02. The large-model stratum
does not contain a true parent/root-matched comparator for MedGemma.

Requires:
    data\model_summary.csv

Run from:
    <repository root>

NO CLI PARAMETERS.

Outputs:
    analysis\05_specialization_by_size\
        specialization_by_size.csv
        large_model_stratum.csv
        SUMMARY.md
"""

from __future__ import annotations

from pathlib import Path
import pandas as pd


# =============================================================================
# CONFIGURATION
# =============================================================================

ROOT = Path(__file__).resolve().parents[1]

SUMMARY_FILE = (
    ROOT
    / "data" / "model_summary.csv"
)

OUTDIR = (
    ROOT
    / "analysis"
    / "05_specialization_by_size"
)

STRATA = [
    {
        "size_stratum": "small_4B",
        "label": "~4B",
        "medical_models": [
            "MediPhi-Instruct-3.8B",
        ],
        "general_models": [
            "Phi-3.5-mini-instruct-3.8B",
        ],
    },
    {
        "size_stratum": "medium_8B",
        "label": "~8B",
        "medical_models": [
            "Llama3.1-Aloe-Beta-8B",
        ],
        "general_models": [
            "Meta-Llama-3.1-8B-Instruct",
        ],
    },
    {
        "size_stratum": "large_27_30B",
        "label": "~27–30B",
        "medical_models": [
            "MedGemma-27B-Text-IT",
        ],
        "general_models": [
            "Muse-Glimmer-30B",
            "Qwen3.8-27B",
        ],
    },
]


# =============================================================================
# MAIN
# =============================================================================

def main() -> int:

    if not SUMMARY_FILE.exists():
        raise FileNotFoundError(
            "Missing Phase 01 model summary:\n"
            f"{SUMMARY_FILE}\n"
            "Run 01_overall_performance_v2.py first."
        )

    OUTDIR.mkdir(
        parents=True,
        exist_ok=True,
    )

    df = pd.read_csv(SUMMARY_FILE)

    model_to_accuracy = dict(
        zip(
            df["model"],
            df["accuracy"],
        )
    )

    # -------------------------------------------------------------------------
    # Validate expected models
    # -------------------------------------------------------------------------

    expected_models = []

    for stratum in STRATA:
        expected_models.extend(
            stratum["medical_models"]
        )
        expected_models.extend(
            stratum["general_models"]
        )

    for model in expected_models:
        if model not in model_to_accuracy:
            raise KeyError(
                f"Expected model missing from Phase 01 summary: {model}"
            )

    # -------------------------------------------------------------------------
    # Stratum-level descriptive contrasts
    # -------------------------------------------------------------------------

    rows = []

    for stratum in STRATA:

        medical_values = [
            float(model_to_accuracy[m])
            for m in stratum["medical_models"]
        ]

        general_values = [
            float(model_to_accuracy[m])
            for m in stratum["general_models"]
        ]

        mean_medical = (
            sum(medical_values)
            / len(medical_values)
        )

        mean_general = (
            sum(general_values)
            / len(general_values)
        )

        rows.append(
            {
                "size_stratum": stratum["size_stratum"],
                "size_label": stratum["label"],
                "medical_models": " | ".join(
                    stratum["medical_models"]
                ),
                "general_models": " | ".join(
                    stratum["general_models"]
                ),
                "medical_models_n": len(
                    stratum["medical_models"]
                ),
                "general_models_n": len(
                    stratum["general_models"]
                ),
                "mean_medical_accuracy": mean_medical,
                "mean_general_accuracy": mean_general,
                "medical_minus_general_pp": (
                    mean_medical
                    - mean_general
                ),
            }
        )

    result_df = pd.DataFrame(rows)

    result_df.to_csv(
        OUTDIR / "specialization_by_size.csv",
        index=False,
    )

    # -------------------------------------------------------------------------
    # Large-model stratum detail
    # -------------------------------------------------------------------------

    large_models = [
        "MedGemma-27B-Text-IT",
        "Muse-Glimmer-30B",
        "Qwen3.8-27B",
    ]

    large_df = (
        df[
            df["model"].isin(large_models)
        ][
            [
                "model",
                "model_class",
                "accuracy",
                "wilson_95_low",
                "wilson_95_high",
                "invalid_rate",
                "truncation_rate",
                "latency_median_s",
            ]
        ]
        .sort_values(
            "accuracy",
            ascending=False,
        )
        .reset_index(drop=True)
    )

    large_df.to_csv(
        OUTDIR / "large_model_stratum.csv",
        index=False,
    )

    # -------------------------------------------------------------------------
    # Markdown summary
    # -------------------------------------------------------------------------

    md = [
        "# Phase 05 — Medical specialization by size class",
        "",
        "This phase is descriptive. Formal matched inference for the ~4B and ~8B "
        "pairs is reported in Phase 02. No new hypothesis tests are introduced here.",
        "",
        "## Size-stratified accuracy contrasts",
        "",
    ]

    for _, row in result_df.iterrows():

        md.append(
            f"- **{row['size_label']}**: medical mean "
            f"**{100*row['mean_medical_accuracy']:.2f}%** vs general mean "
            f"**{100*row['mean_general_accuracy']:.2f}%**; "
            f"difference **{100*row['medical_minus_general_pp']:+.2f} pp**"
        )

    md += [
        "",
        "## Large-model stratum detail",
        "",
    ]

    for _, row in large_df.iterrows():

        md.append(
            f"- **{row['model']}** ({row['model_class']}): "
            f"accuracy **{100*row['accuracy']:.2f}%** "
            f"(95% CI {100*row['wilson_95_low']:.2f}–"
            f"{100*row['wilson_95_high']:.2f}%); "
            f"invalid **{100*row['invalid_rate']:.2f}%**; "
            f"truncation **{100*row['truncation_rate']:.2f}%**; "
            f"median latency **{row['latency_median_s']:.3f} s**"
        )

    md += [
        "",
        "## Interpretation rule",
        "",
        (
            "The ~4B and ~8B strata contain one medical and one closely matched "
            "general-purpose model and are interpreted together with Phase 02. "
            "The ~27–30B stratum is not parent/root matched: MedGemma is compared "
            "descriptively with two similarly sized general-purpose models "
            "(Glimmer and Qwen), so the large-model contrast should not be interpreted "
            "as a causal effect of medical specialization."
        ),
    ]

    (OUTDIR / "SUMMARY.md").write_text(
        "\n".join(md) + "\n",
        encoding="utf-8",
    )

    # -------------------------------------------------------------------------
    # Console
    # -------------------------------------------------------------------------

    print()
    print("PHASE 05 — MEDICAL SPECIALIZATION BY SIZE CLASS")
    print("=" * 92)

    for _, row in result_df.iterrows():
        print(
            f"{row['size_label']:9s} "
            f"medical={100*row['mean_medical_accuracy']:6.2f}% | "
            f"general={100*row['mean_general_accuracy']:6.2f}% | "
            f"delta={100*row['medical_minus_general_pp']:+6.2f} pp"
        )

    print()
    print("Large-model stratum")
    print("-" * 40)

    for _, row in large_df.iterrows():
        print(
            f"{row['model'][:35]:35s} "
            f"accuracy={100*row['accuracy']:6.2f}% | "
            f"invalid={100*row['invalid_rate']:6.2f}% | "
            f"trunc={100*row['truncation_rate']:6.2f}% | "
            f"latency={row['latency_median_s']:7.3f}s"
        )

    print()
    print(f"Outputs: {OUTDIR}")

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
