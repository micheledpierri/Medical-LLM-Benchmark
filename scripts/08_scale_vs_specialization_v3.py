#!/usr/bin/env python3
r"""
08_scale_vs_specialization_v3.py

Definitive study — Phase 08 (audited version, v3)
Exploratory model-level analysis of scale versus medical specialization.

Key methodological update from v1/v2
---------------------------------
Model scale is defined primarily as the parameter count of the TEXT LANGUAGE
MODEL participating in the benchmark, rather than the advertised multimodal
total or the rounded model-name label.

This matters especially for multimodal models with a separate perception
encoder. The medical benchmark was text-only; therefore, parameters belonging
to a separate vision/perception encoder are not counted in the primary scale
variable.

A secondary sensitivity analysis repeats the main scale analyses using the
rounded nominal/model-label sizes previously used in v1.

Inferential unit
----------------
MODEL (n=7), not benchmark item. This avoids pseudo-replication.

Interpretation
--------------
Exploratory association only. The analysis does NOT estimate a causal scaling
law and cannot separate parameter count from architecture, pretraining data,
training compute, post-training, model family, or other model-level factors.

Requires
--------
data\model_summary.csv

Run from
--------
<repository root>

NO CLI PARAMETERS.

Outputs
-------
analysis\08_scale_vs_specialization\
    parameter_architecture_audit.csv
    model_level_scale_data.csv
    correlations.csv
    regression_models.csv
    variance_accounting.csv
    leave_one_out.csv
    nominal_size_sensitivity.csv
    SUMMARY.md
"""

from __future__ import annotations

import itertools
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats
import statsmodels.api as sm


# =============================================================================
# CONFIGURATION
# =============================================================================

ROOT = Path(__file__).resolve().parents[1]
PHASE01 = ROOT / "data" / "model_summary.csv"
OUTDIR = ROOT / "analysis" / "08_scale_vs_specialization"

EXPECTED_MODELS = 7

# ---------------------------------------------------------------------------
# Audited model metadata.
#
# primary_text_parameters_b:
#   Parameter count of the text language model used for the text-only medical
#   benchmark.
#
# nominal_label_parameters_b:
#   Rounded size previously inferred from the public model name / advertised
#   class. Retained ONLY for sensitivity analysis.
#
# For Muse-Glimmer-30B:
#   Public documentation reports ~29.6B total parameters including a ~1.8B
#   perception encoder. Therefore text-LM parameters are approximated as
#   29.6 - 1.8 = 27.8B for the primary text-only scale analysis.
#
# No evaluated model is treated as an MoE model in the primary audit.
# ---------------------------------------------------------------------------

MODEL_AUDIT = {
    "MediPhi-Instruct-3.8B": {
        "developer": "Microsoft",
        "base_family": "Phi-3.5 mini",
        "architecture": "Dense decoder-only Transformer",
        "dense_or_moe": "Dense",
        "is_moe": False,
        "medical_specialized": 1,
        "primary_text_parameters_b": 3.8,
        "nominal_label_parameters_b": 3.8,
        "multimodal_total_parameters_b": np.nan,
        "separate_vision_encoder_b": np.nan,
        "scale_note": "Medical specialization of Phi-3.5-mini; same 3.8B dense text architecture.",
    },
    "Phi-3.5-mini-instruct-3.8B": {
        "developer": "Microsoft",
        "base_family": "Phi-3.5 mini",
        "architecture": "Dense decoder-only Transformer",
        "dense_or_moe": "Dense",
        "is_moe": False,
        "medical_specialized": 0,
        "primary_text_parameters_b": 3.8,
        "nominal_label_parameters_b": 3.8,
        "multimodal_total_parameters_b": np.nan,
        "separate_vision_encoder_b": np.nan,
        "scale_note": "Official model card reports 3.8B parameters.",
    },
    "Llama3.1-Aloe-Beta-8B": {
        "developer": "HPAI-BSC",
        "base_family": "Llama 3.1 8B",
        "architecture": "Causal decoder-only Transformer",
        "dense_or_moe": "Dense/non-MoE",
        "is_moe": False,
        "medical_specialized": 1,
        "primary_text_parameters_b": 8.0,
        "nominal_label_parameters_b": 8.0,
        "multimodal_total_parameters_b": np.nan,
        "separate_vision_encoder_b": np.nan,
        "scale_note": "Healthcare fine-tune/merge based on Meta Llama 3.1 8B.",
    },
    "Meta-Llama-3.1-8B-Instruct": {
        "developer": "Meta",
        "base_family": "Llama 3.1",
        "architecture": "Autoregressive Transformer",
        "dense_or_moe": "Dense/non-MoE",
        "is_moe": False,
        "medical_specialized": 0,
        "primary_text_parameters_b": 8.0,
        "nominal_label_parameters_b": 8.0,
        "multimodal_total_parameters_b": np.nan,
        "separate_vision_encoder_b": np.nan,
        "scale_note": "Official model card reports 8B parameters.",
    },
    "MedGemma-27B-Text-IT": {
        "developer": "Google",
        "base_family": "Gemma 3",
        "architecture": "Decoder-only Transformer",
        "dense_or_moe": "Dense/non-MoE",
        "is_moe": False,
        "medical_specialized": 1,
        "primary_text_parameters_b": 27.0,
        "nominal_label_parameters_b": 27.0,
        "multimodal_total_parameters_b": 27.0,
        "separate_vision_encoder_b": 0.0,
        "scale_note": "27B MedGemma variant is text-only and based on Gemma 3.",
    },
    "Muse-Glimmer-30B": {
        "developer": "Meta",
        "base_family": "Muse Glimmer",
        "architecture": "Dense causal Transformer with separate perception encoder",
        "dense_or_moe": "Dense",
        "is_moe": False,
        "medical_specialized": 0,
        "primary_text_parameters_b": 27.8,
        "nominal_label_parameters_b": 30.0,
        "multimodal_total_parameters_b": 29.6,
        "separate_vision_encoder_b": 1.8,
        "scale_note": "Primary text size derived as ~29.6B total minus ~1.8B perception encoder = ~27.8B.",
    },
    "Qwen3.8-27B": {
        "developer": "Qwen",
        "base_family": "Qwen3.8",
        "architecture": "Dense causal language model with separate vision encoder",
        "dense_or_moe": "Dense",
        "is_moe": False,
        "medical_specialized": 0,
        "primary_text_parameters_b": 27.0,
        "nominal_label_parameters_b": 27.0,
        "multimodal_total_parameters_b": np.nan,
        "separate_vision_encoder_b": np.nan,
        "scale_note": "Official model card reports 27B parameters for the language model.",
    },
}

SHORT = {
    "MediPhi-Instruct-3.8B": "MediPhi 3.8B",
    "Phi-3.5-mini-instruct-3.8B": "Phi-3.5 mini 3.8B",
    "Llama3.1-Aloe-Beta-8B": "Aloe 8B",
    "Meta-Llama-3.1-8B-Instruct": "Llama 3.1 8B",
    "MedGemma-27B-Text-IT": "MedGemma 27B",
    "Muse-Glimmer-30B": "Glimmer 30B",
    "Qwen3.8-27B": "Qwen3.8 27B",
}


# =============================================================================
# STATISTICAL HELPERS
# =============================================================================

def exact_permutation_p(x: np.ndarray, y: np.ndarray, method: str) -> tuple[float, int]:
    """
    Exact two-sided permutation p-value from all n! permutations of y.
    n=7 -> 5040 permutations.
    """
    if method == "pearson":
        observed = stats.pearsonr(x, y).statistic
        fn = lambda a, b: stats.pearsonr(a, b).statistic
    elif method == "spearman":
        observed = stats.spearmanr(x, y).statistic
        fn = lambda a, b: stats.spearmanr(a, b).statistic
    else:
        raise ValueError(method)

    extreme = 0
    total = 0
    tol = 1e-12

    for perm in itertools.permutations(y.tolist()):
        s = fn(x, np.asarray(perm, dtype=float))
        if abs(s) >= abs(observed) - tol:
            extreme += 1
        total += 1

    return extreme / total, total


def fit_ols(y: np.ndarray, predictors: pd.DataFrame, model_name: str):
    X = sm.add_constant(predictors.astype(float), has_constant="add")
    fit = sm.OLS(y, X).fit()

    row = {
        "model": model_name,
        "n_models": int(fit.nobs),
        "r_squared": float(fit.rsquared),
        "adjusted_r_squared": float(fit.rsquared_adj),
        "aic": float(fit.aic),
        "bic": float(fit.bic),
        "rmse_in_sample": float(np.sqrt(np.mean(np.square(fit.resid)))),
    }

    for name in fit.params.index:
        row[f"coef_{name}"] = float(fit.params[name])
        row[f"se_{name}"] = float(fit.bse[name])
        row[f"p_{name}"] = float(fit.pvalues[name])

    return fit, row


def fmt_p(p: float) -> str:
    return "<0.001" if p < 0.001 else f"{p:.4f}"


def analyze_scale(df: pd.DataFrame, size_col: str, label: str):
    size = df[size_col].to_numpy(float)
    log_size = np.log10(size)
    accuracy = df["accuracy"].to_numpy(float)

    rho = stats.spearmanr(size, accuracy).statistic
    rho_p, rho_n = exact_permutation_p(size, accuracy, "spearman")

    r = stats.pearsonr(log_size, accuracy).statistic
    r_p, r_n = exact_permutation_p(log_size, accuracy, "pearson")

    spec_df = df[["medical_specialized"]].copy()
    size_df = pd.DataFrame({"log10_size": log_size})
    both_df = pd.DataFrame({
        "log10_size": log_size,
        "medical_specialized": df["medical_specialized"].to_numpy(float),
    })

    fit_spec, row_spec = fit_ols(
        accuracy, spec_df, f"{label}: specialization_only"
    )
    fit_size, row_size = fit_ols(
        accuracy, size_df, f"{label}: size_only"
    )
    fit_both, row_both = fit_ols(
        accuracy, both_df, f"{label}: size_plus_specialization"
    )

    correlations = [
        {
            "scale_definition": label,
            "analysis": "Spearman: size vs accuracy",
            "coefficient": float(rho),
            "exact_permutation_p": float(rho_p),
            "n_permutations": rho_n,
        },
        {
            "scale_definition": label,
            "analysis": "Pearson: log10(size) vs accuracy",
            "coefficient": float(r),
            "exact_permutation_p": float(r_p),
            "n_permutations": r_n,
        },
    ]

    variance = {
        "scale_definition": label,
        "r2_specialization_only": float(fit_spec.rsquared),
        "r2_size_only": float(fit_size.rsquared),
        "r2_combined": float(fit_both.rsquared),
        "incremental_r2_size_beyond_specialization": float(
            fit_both.rsquared - fit_spec.rsquared
        ),
        "incremental_r2_specialization_beyond_size": float(
            fit_both.rsquared - fit_size.rsquared
        ),
        "size_only_slope": float(fit_size.params["log10_size"]),
        "combined_size_slope": float(fit_both.params["log10_size"]),
        "combined_specialization_coef": float(
            fit_both.params["medical_specialized"]
        ),
    }

    return correlations, [row_spec, row_size, row_both], variance, fit_size, fit_both


# =============================================================================
# MAIN
# =============================================================================

def main() -> int:
    if not PHASE01.exists():
        raise FileNotFoundError(f"Missing Phase 01 summary:\n{PHASE01}")

    OUTDIR.mkdir(parents=True, exist_ok=True)

    phase01 = pd.read_csv(PHASE01)

    required = set(MODEL_AUDIT)
    found = set(phase01["model"])
    missing = required - found
    if missing:
        raise RuntimeError(
            "Missing evaluable models in Phase 01:\n" + "\n".join(sorted(missing))
        )

    # -------------------------------------------------------------------------
    # Parameter / architecture audit table
    # -------------------------------------------------------------------------
    audit_rows = []
    for model, meta in MODEL_AUDIT.items():
        audit_rows.append({
            "model": model,
            "model_short": SHORT[model],
            **meta,
        })

    audit = pd.DataFrame(audit_rows)
    audit.to_csv(OUTDIR / "parameter_architecture_audit.csv", index=False)

    # -------------------------------------------------------------------------
    # Merge audited scale metadata with frozen accuracy
    # -------------------------------------------------------------------------
    df = phase01[
        phase01["model"].isin(required)
    ][["model", "accuracy"]].copy()

    if len(df) != EXPECTED_MODELS:
        raise RuntimeError(
            f"Expected {EXPECTED_MODELS} evaluable models, found {len(df)}"
        )

    df = df.merge(
        audit[
            [
                "model",
                "model_short",
                "medical_specialized",
                "primary_text_parameters_b",
                "nominal_label_parameters_b",
                "developer",
                "base_family",
                "architecture",
                "dense_or_moe",
                "is_moe",
            ]
        ],
        on="model",
        how="left",
        validate="one_to_one",
    )

    df["model_type"] = np.where(
        df["medical_specialized"] == 1,
        "Medical-specialized",
        "General-purpose",
    )
    df["accuracy_percent"] = 100 * df["accuracy"]
    df["log10_primary_text_parameters_b"] = np.log10(
        df["primary_text_parameters_b"]
    )
    df["log10_nominal_label_parameters_b"] = np.log10(
        df["nominal_label_parameters_b"]
    )

    df = df.sort_values(
        ["primary_text_parameters_b", "medical_specialized"],
        ascending=[True, False],
    ).reset_index(drop=True)

    df.to_csv(OUTDIR / "model_level_scale_data.csv", index=False)

    # Sanity check: no true MoE model should be silently treated as ordinary dense size.
    # Use an explicit boolean flag rather than substring matching, because labels such
    # as "Dense/non-MoE" legitimately contain the letters "MoE".
    if audit["is_moe"].fillna(False).astype(bool).any():
        moe_models = audit.loc[
            audit["is_moe"].fillna(False).astype(bool),
            "model"
        ].tolist()

        raise RuntimeError(
            "True MoE model detected in audit. Active-vs-total parameter handling "
            "must be explicitly defined before analysis. Models: "
            + ", ".join(moe_models)
        )

    # -------------------------------------------------------------------------
    # Primary analysis: audited TEXT-LM parameter count
    # -------------------------------------------------------------------------
    corr_primary, reg_primary, var_primary, fit_size_primary, fit_both_primary = (
        analyze_scale(
            df,
            "primary_text_parameters_b",
            "audited_text_lm_parameters",
        )
    )

    # -------------------------------------------------------------------------
    # Sensitivity: rounded nominal/model-label size used in v1
    # -------------------------------------------------------------------------
    corr_nominal, reg_nominal, var_nominal, _, _ = analyze_scale(
        df,
        "nominal_label_parameters_b",
        "nominal_model_label_parameters",
    )

    correlations = pd.DataFrame(corr_primary + corr_nominal)
    correlations.to_csv(OUTDIR / "correlations.csv", index=False)

    regressions = pd.DataFrame(reg_primary + reg_nominal)
    regressions.to_csv(OUTDIR / "regression_models.csv", index=False)

    variance = pd.DataFrame([var_primary, var_nominal])
    variance.to_csv(OUTDIR / "variance_accounting.csv", index=False)

    # Compact sensitivity comparison.
    sensitivity = pd.DataFrame([
        {
            "metric": "Spearman rho",
            "audited_text_lm": corr_primary[0]["coefficient"],
            "nominal_label": corr_nominal[0]["coefficient"],
        },
        {
            "metric": "Spearman exact permutation p",
            "audited_text_lm": corr_primary[0]["exact_permutation_p"],
            "nominal_label": corr_nominal[0]["exact_permutation_p"],
        },
        {
            "metric": "Pearson r log10(size)",
            "audited_text_lm": corr_primary[1]["coefficient"],
            "nominal_label": corr_nominal[1]["coefficient"],
        },
        {
            "metric": "Pearson exact permutation p",
            "audited_text_lm": corr_primary[1]["exact_permutation_p"],
            "nominal_label": corr_nominal[1]["exact_permutation_p"],
        },
        {
            "metric": "R2 size only",
            "audited_text_lm": var_primary["r2_size_only"],
            "nominal_label": var_nominal["r2_size_only"],
        },
        {
            "metric": "R2 combined",
            "audited_text_lm": var_primary["r2_combined"],
            "nominal_label": var_nominal["r2_combined"],
        },
        {
            "metric": "Incremental R2 specialization beyond size",
            "audited_text_lm": var_primary[
                "incremental_r2_specialization_beyond_size"
            ],
            "nominal_label": var_nominal[
                "incremental_r2_specialization_beyond_size"
            ],
        },
    ])
    sensitivity.to_csv(
        OUTDIR / "nominal_size_sensitivity.csv",
        index=False,
    )

    # -------------------------------------------------------------------------
    # Leave-one-model-out sensitivity using PRIMARY audited text-LM size
    # -------------------------------------------------------------------------
    loo_rows = []

    for excluded in df["model"]:
        sub = df[df["model"] != excluded].copy()
        y = sub["accuracy"].to_numpy(float)
        log_size = np.log10(
            sub["primary_text_parameters_b"].to_numpy(float)
        )

        rho = stats.spearmanr(
            sub["primary_text_parameters_b"],
            sub["accuracy"],
        ).statistic

        fit_size, _ = fit_ols(
            y,
            pd.DataFrame({"log10_size": log_size}),
            "size_only",
        )

        fit_both, _ = fit_ols(
            y,
            pd.DataFrame({
                "log10_size": log_size,
                "medical_specialized":
                    sub["medical_specialized"].to_numpy(float),
            }),
            "size_plus_specialization",
        )

        loo_rows.append({
            "excluded_model": excluded,
            "excluded_model_short": SHORT[excluded],
            "spearman_rho": float(rho),
            "size_only_r_squared": float(fit_size.rsquared),
            "size_only_log10_size_coef": float(
                fit_size.params["log10_size"]
            ),
            "combined_r_squared": float(fit_both.rsquared),
            "combined_log10_size_coef": float(
                fit_both.params["log10_size"]
            ),
            "combined_specialization_coef": float(
                fit_both.params["medical_specialized"]
            ),
        })

    loo = pd.DataFrame(loo_rows)
    loo.to_csv(OUTDIR / "leave_one_out.csv", index=False)

    # -------------------------------------------------------------------------
    # Summary
    # -------------------------------------------------------------------------
    primary_spearman = corr_primary[0]
    primary_pearson = corr_primary[1]

    rho_min = loo["spearman_rho"].min()
    rho_max = loo["spearman_rho"].max()
    r2_min = loo["size_only_r_squared"].min()
    r2_max = loo["size_only_r_squared"].max()

    size_coef_min = loo["combined_log10_size_coef"].min()
    size_coef_max = loo["combined_log10_size_coef"].max()
    spec_coef_min = loo["combined_specialization_coef"].min()
    spec_coef_max = loo["combined_specialization_coef"].max()

    md = [
        "# Phase 08 — Scale versus medical specialization (audited v3)",
        "",
        "This exploratory analysis uses the **model as the inferential unit (n=7)**.",
        "",
        "## Parameter and architecture audit",
        "",
        (
            "The primary scale variable is the parameter count of the **text language "
            "model participating in the text-only benchmark**, rather than advertised "
            "multimodal total parameters or rounded model-name labels."
        ),
        "",
        (
            "All seven evaluated models were classified as dense/non-MoE for this "
            "analysis; therefore no active-vs-total MoE parameter correction was required."
        ),
        "",
        (
            "Muse-Glimmer-30B required the main audit adjustment: public documentation "
            "reports approximately 29.6B total parameters including an approximately "
            "1.8B perception encoder. The primary text-LM scale value was therefore "
            "set to approximately **27.8B**. The previous nominal 30B value is retained "
            "only in a sensitivity analysis."
        ),
        "",
        "## Primary association using audited text-LM parameter count",
        "",
        (
            f"- Spearman rho: **{primary_spearman['coefficient']:.3f}**, "
            f"exact permutation **p={fmt_p(primary_spearman['exact_permutation_p'])}**."
        ),
        (
            f"- Pearson r for log10(text-LM parameters): "
            f"**{primary_pearson['coefficient']:.3f}**, "
            f"exact permutation **p={fmt_p(primary_pearson['exact_permutation_p'])}**."
        ),
        "",
        "## Variance accounting",
        "",
        (
            f"- Specialization-only R²: "
            f"**{var_primary['r2_specialization_only']:.3f}**."
        ),
        (
            f"- Size-only R²: "
            f"**{var_primary['r2_size_only']:.3f}**."
        ),
        (
            f"- Size + specialization R²: "
            f"**{var_primary['r2_combined']:.3f}**."
        ),
        (
            f"- Incremental R² for size beyond specialization: "
            f"**{var_primary['incremental_r2_size_beyond_specialization']:.3f}**."
        ),
        (
            f"- Incremental R² for specialization beyond size: "
            f"**{var_primary['incremental_r2_specialization_beyond_size']:.3f}**."
        ),
        "",
        "## Exploratory coefficients",
        "",
        (
            f"- Size-only slope: "
            f"**{100*var_primary['size_only_slope']:.2f} percentage points** "
            f"per +1 log10(text-LM parameter billions)."
        ),
        (
            f"- Combined-model size coefficient: "
            f"**{100*var_primary['combined_size_slope']:.2f} pp**."
        ),
        (
            f"- Combined-model medical-specialization coefficient: "
            f"**{100*var_primary['combined_specialization_coef']:+.2f} pp**."
        ),
        "",
        "## Leave-one-model-out sensitivity",
        "",
        (
            f"- Spearman rho ranged from **{rho_min:.3f} to {rho_max:.3f}**."
        ),
        (
            f"- Size-only R² ranged from **{r2_min:.3f} to {r2_max:.3f}**."
        ),
        (
            f"- Combined-model size coefficient ranged from "
            f"**{100*size_coef_min:.2f} to {100*size_coef_max:.2f} pp**."
        ),
        (
            f"- Combined-model specialization coefficient ranged from "
            f"**{100*spec_coef_min:+.2f} to {100*spec_coef_max:+.2f} pp**."
        ),
        "",
        "## Nominal-size sensitivity",
        "",
        (
            f"- Using the previous rounded/model-label size definition produced "
            f"Spearman rho **{corr_nominal[0]['coefficient']:.3f}** and "
            f"size-only R² **{var_nominal['r2_size_only']:.3f}**."
        ),
        (
            "This sensitivity analysis is intended to show whether the central scale "
            "association depends materially on the Glimmer multimodal parameter audit."
        ),
        "",
        "## Interpretation rule",
        "",
        (
            "The analysis evaluates whether observed between-model medical benchmark "
            "performance is more closely associated with audited text-model scale than "
            "with the binary medical/general-purpose label."
        ),
        (
            "It must not be interpreted as a causal scaling law. Parameter count is "
            "correlated with architecture, pretraining corpus, training compute, "
            "post-training, model family, and other unmeasured model-level properties."
        ),
    ]

    (OUTDIR / "SUMMARY.md").write_text(
        "\n".join(md) + "\n",
        encoding="utf-8",
    )

    print()
    print("PHASE 08 v3 — AUDITED SCALE VERSUS MEDICAL SPECIALIZATION")
    print("=" * 88)
    print(
        f"Primary audited text-LM Spearman rho = "
        f"{primary_spearman['coefficient']:.4f}; "
        f"exact p = {primary_spearman['exact_permutation_p']:.6f}"
    )
    print(
        f"Primary audited text-LM Pearson r = "
        f"{primary_pearson['coefficient']:.4f}; "
        f"exact p = {primary_pearson['exact_permutation_p']:.6f}"
    )
    print()
    print(f"R2 specialization only = {var_primary['r2_specialization_only']:.4f}")
    print(f"R2 size only           = {var_primary['r2_size_only']:.4f}")
    print(f"R2 combined            = {var_primary['r2_combined']:.4f}")
    print()
    print(
        f"Nominal-size sensitivity: rho={corr_nominal[0]['coefficient']:.4f}, "
        f"R2 size-only={var_nominal['r2_size_only']:.4f}"
    )
    print()
    print(f"Outputs: {OUTDIR}")

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
