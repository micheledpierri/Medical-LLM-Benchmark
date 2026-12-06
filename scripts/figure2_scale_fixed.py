#!/usr/bin/env python3
"""
Figure 2 — model scale, overall benchmark accuracy, and dataset-specific scale association.

Two panels:
  A. Overall accuracy versus audited text-LM parameter count.
  B. Spearman rho between audited text-LM parameter count and accuracy by benchmark.

Outputs (no title/caption embedded):
  Figure2_colour.pdf / .eps / .tiff / .png
  Figure2_bw.pdf     / .eps / .tiff / .png

Raster outputs are 600 dpi. Medical/general-purpose models are distinguished by
both marker shape and colour, so the figure remains interpretable in B/W.

Values below reproduce the frozen Phase 08/09 analyses. They can be overridden
from CSV files with --model-csv and --dataset-csv.
"""

from __future__ import annotations

import argparse
from pathlib import Path

import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.ticker import NullLocator
import numpy as np
import pandas as pd


DEFAULT_MODELS = pd.DataFrame([
    ("Muse-Glimmer-30B", "general", 27.8, 81.16),
    ("Qwen3.8-27B", "general", 27.0, 80.88),
    ("MedGemma-27B-Text-IT", "medical", 27.0, 69.96),
    ("Llama3.1-Aloe-Beta-8B", "medical", 8.0, 56.88),
    ("Meta-Llama-3.1-8B-Instruct", "general", 8.0, 54.96),
    ("MediPhi-Instruct-3.8B", "medical", 3.8, 50.12),
    ("Phi-3.5-mini-instruct-3.8B", "general", 3.8, 49.44),
], columns=["model", "model_class", "parameters_b", "accuracy_pct"])

DEFAULT_DATASETS = pd.DataFrame([
    ("MedQA", 0.973, 0.0032),
    ("MedMCQA", 0.973, 0.0032),
    ("PubMedQA", 0.294, 0.5111),
    ("MedCalc-Bench", 0.973, 0.0032),
    ("MedExpQA", 0.624, 0.1460),
    ("MMLU medical", 0.918, 0.0063),
], columns=["dataset", "spearman_rho", "p_exact"])

SHORT_LABELS = {
    "Muse-Glimmer-30B": "Glimmer",
    "Qwen3.8-27B": "Qwen",
    "MedGemma-27B-Text-IT": "MedGemma",
    "Llama3.1-Aloe-Beta-8B": "Aloe",
    "Meta-Llama-3.1-8B-Instruct": "Llama 3.1",
    "MediPhi-Instruct-3.8B": "MediPhi",
    "Phi-3.5-mini-instruct-3.8B": "Phi-3.5",
}


def load_or_default(path: Path | None, default: pd.DataFrame, required: list[str]) -> pd.DataFrame:
    if path is None:
        return default.copy()
    df = pd.read_csv(path)
    missing = [c for c in required if c not in df.columns]
    if missing:
        raise ValueError(f"{path}: missing columns {missing}")
    return df[required].copy()


def _panel_label(ax, label: str) -> None:
    ax.text(
        0.03, 0.96, label,
        transform=ax.transAxes,
        va="top", ha="left",
        fontweight="bold", fontsize=11,
        bbox=dict(facecolor="white", edgecolor="none", boxstyle="square,pad=0.15"),
        zorder=10,
    )


def draw_figure(models: pd.DataFrame, datasets: pd.DataFrame, bw: bool) -> plt.Figure:
    fig, (ax1, ax2) = plt.subplots(
        1, 2, figsize=(8.2, 3.7), gridspec_kw={"width_ratios": [1.08, 1.0]}
    )

    # Panel A ---------------------------------------------------------------
    marker_map = {"general": "o", "medical": "s"}
    if bw:
        face_map = {"general": "white", "medical": "0.35"}
        edge_map = {"general": "black", "medical": "black"}
    else:
        face_map = {"general": "#0072B2", "medical": "#D55E00"}
        edge_map = {"general": "#0072B2", "medical": "#D55E00"}

    for cls in ["general", "medical"]:
        sub = models[models["model_class"] == cls]
        ax1.scatter(
            sub["parameters_b"], sub["accuracy_pct"],
            s=52, marker=marker_map[cls],
            facecolors=face_map[cls], edgecolors=edge_map[cls], linewidths=1.1,
            zorder=3,
        )

    xlog = np.log10(models["parameters_b"].to_numpy(float))
    y = models["accuracy_pct"].to_numpy(float)
    coef = np.polyfit(xlog, y, 1)
    xgrid = np.logspace(np.log10(models["parameters_b"].min() * 0.9), np.log10(models["parameters_b"].max() * 1.08), 200)
    ygrid = coef[0] * np.log10(xgrid) + coef[1]
    ax1.plot(xgrid, ygrid, linewidth=1.0, linestyle="--", color="0.25" if bw else "0.35", zorder=2)

    offsets = {
        "Muse-Glimmer-30B": (7, 7),
        "Qwen3.8-27B": (-37, -14),
        "MedGemma-27B-Text-IT": (7, 4),
        "Llama3.1-Aloe-Beta-8B": (7, 7),
        "Meta-Llama-3.1-8B-Instruct": (7, -14),
        "MediPhi-Instruct-3.8B": (7, 9),
        "Phi-3.5-mini-instruct-3.8B": (7, -15),
    }
    for _, r in models.iterrows():
        dx, dy = offsets.get(r["model"], (4, 4))
        ax1.annotate(
            SHORT_LABELS.get(r["model"], r["model"]),
            (r["parameters_b"], r["accuracy_pct"]),
            xytext=(dx, dy), textcoords="offset points", fontsize=7.3,
        )

    ax1.set_xscale("log")
    ax1.set_xlim(3.2, 34)
    ax1.set_xticks([4, 8, 16, 32])
    ax1.set_xticklabels(["4", "8", "16", "32"])
    ax1.xaxis.set_minor_locator(NullLocator())
    ax1.set_ylim(44, 86)
    ax1.set_xlabel("Audited text-LM parameters (billions)")
    ax1.set_ylabel("Overall accuracy (%)")
    ax1.grid(axis="y", linewidth=0.5, color="0.88")
    _panel_label(ax1, "A")
    ax1.text(0.03, 0.86, r"$\rho$ = 0.973; exact p = 0.0032", transform=ax1.transAxes, fontsize=7.7)

    legend_handles = [
        Line2D([0], [0], marker="o", linestyle="None", markersize=6.5,
               markerfacecolor=face_map["general"], markeredgecolor=edge_map["general"], label="General-purpose"),
        Line2D([0], [0], marker="s", linestyle="None", markersize=6.5,
               markerfacecolor=face_map["medical"], markeredgecolor=edge_map["medical"], label="Medical-specialized"),
    ]
    ax1.legend(handles=legend_handles, frameon=False, fontsize=7.5, loc="lower right")

    # Panel B ---------------------------------------------------------------
    d = datasets.copy()
    yloc = np.arange(len(d))[::-1]
    rho = d["spearman_rho"].to_numpy(float)
    pvals = d["p_exact"].to_numpy(float)

    if bw:
        point_face = "0.25"
        point_edge = "black"
    else:
        point_face = "#009E73"
        point_edge = "#00694F"

    ax2.axvline(0, linewidth=0.7, color="0.45")
    ax2.hlines(yloc, 0, rho, linewidth=1.1, color="0.55")
    ax2.scatter(rho, yloc, s=42, marker="o", facecolors=point_face, edgecolors=point_edge, linewidths=0.8, zorder=3)

    for x, yv, p in zip(rho, yloc, pvals):
        ptxt = "p<0.01" if p < 0.01 else f"p={p:.3f}"
        ax2.text(x + 0.035, yv, ptxt, va="center", fontsize=7.1, clip_on=False)

    ax2.set_yticks(yloc)
    ax2.set_yticklabels(d["dataset"])
    ax2.set_xlim(0, 1.18)
    ax2.set_xlabel("Spearman correlation with model scale")
    ax2.grid(axis="x", linewidth=0.5, color="0.88")
    _panel_label(ax2, "B")

    for ax in (ax1, ax2):
        ax.spines["top"].set_visible(False)
        ax.spines["right"].set_visible(False)
        ax.tick_params(labelsize=8)
        ax.xaxis.label.set_size(8.5)
        ax.yaxis.label.set_size(8.5)

    fig.subplots_adjust(left=0.085, right=0.99, bottom=0.18, top=0.98, wspace=0.52)
    return fig


def save_all(fig: plt.Figure, outdir: Path, stem: str) -> None:
    outdir.mkdir(parents=True, exist_ok=True)
    fig.savefig(outdir / f"{stem}.pdf", bbox_inches="tight")
    fig.savefig(outdir / f"{stem}.eps", bbox_inches="tight")
    fig.savefig(outdir / f"{stem}.png", dpi=600, bbox_inches="tight")
    fig.savefig(outdir / f"{stem}.tiff", dpi=600, bbox_inches="tight", pil_kwargs={"compression": "tiff_lzw"})


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--root", type=Path, default=Path(__file__).resolve().parents[1])
    parser.add_argument("--model-csv", type=Path, default=None,
                        help="Optional CSV overriding frozen Phase-08 model data. Columns: model,model_class,parameters_b,accuracy_pct")
    parser.add_argument("--dataset-csv", type=Path, default=None,
                        help="Optional CSV overriding frozen Phase-09 data. Columns: dataset,spearman_rho,p_exact")
    parser.add_argument("--outdir", type=Path, default=None)
    args = parser.parse_args()

    model_csv = args.model_csv
    dataset_csv = args.dataset_csv
    if model_csv is not None and not model_csv.is_absolute():
        model_csv = args.root / model_csv
    if dataset_csv is not None and not dataset_csv.is_absolute():
        dataset_csv = args.root / dataset_csv

    models = load_or_default(model_csv, DEFAULT_MODELS, ["model", "model_class", "parameters_b", "accuracy_pct"])
    datasets = load_or_default(dataset_csv, DEFAULT_DATASETS, ["dataset", "spearman_rho", "p_exact"])

    outdir = args.outdir or (args.root / "manuscript" / "figures")
    if not outdir.is_absolute():
        outdir = args.root / outdir

    for bw, suffix in [(False, "colour"), (True, "bw")]:
        fig = draw_figure(models, datasets, bw=bw)
        save_all(fig, outdir, f"Figure2_{suffix}")
        plt.close(fig)

    print(f"Outputs: {outdir}")
    print("Created Figure 2 in PDF/EPS/TIFF/PNG, colour and B/W, with no embedded title/caption.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
