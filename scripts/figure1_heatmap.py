#!/usr/bin/env python3
"""
Figure 1 — model-by-benchmark accuracy heatmap for the Medical LLM study.

Target journal: Journal of Medical Systems (Springer).

Outputs (no title/caption embedded):
  Figure1_colour.pdf / .eps / .tiff / .png
  Figure1_bw.pdf     / .eps / .tiff / .png

Raster outputs are 600 dpi. Vector outputs are PDF/EPS.
The figure remains interpretable in grayscale because every cell contains the
numeric accuracy value.

Expected input
--------------
A CSV containing dataset-specific model accuracy, either:

LONG format:
    model,dataset,accuracy
    Muse-Glimmer-30B,medqa,0.8783
    ...

or WIDE format:
    model,medqa,medmcqa,pubmedqa,medcalc_bench,medexpqa,mmlu
    Muse-Glimmer-30B,0.8783,...

Accuracy may be supplied as fractions (0-1) or percentages (0-100).

Default project root:
    <repository root>

Example:
    python scripts/figure1_heatmap.py
    python scripts/figure1_heatmap.py --input data/accuracy_by_dataset.csv
"""

from __future__ import annotations

import argparse
from pathlib import Path
import sys

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd


MODEL_ORDER = [
    "Muse-Glimmer-30B",
    "Qwen3.8-27B",
    "MedGemma-27B-Text-IT",
    "Llama3.1-Aloe-Beta-8B",
    "Meta-Llama-3.1-8B-Instruct",
    "MediPhi-Instruct-3.8B",
    "Phi-3.5-mini-instruct-3.8B",
]

MODEL_LABELS = {
    "Muse-Glimmer-30B": "Muse-Glimmer 30B",
    "Qwen3.8-27B": "Qwen3.8 27B",
    "MedGemma-27B-Text-IT": "MedGemma 27B",
    "Llama3.1-Aloe-Beta-8B": "Llama3.1-Aloe 8B",
    "Meta-Llama-3.1-8B-Instruct": "Llama 3.1 8B",
    "MediPhi-Instruct-3.8B": "MediPhi 3.8B",
    "Phi-3.5-mini-instruct-3.8B": "Phi-3.5 mini 3.8B",
}

DATASET_ORDER = [
    "medqa",
    "medmcqa",
    "pubmedqa",
    "medcalc_bench",
    "medexpqa",
    "mmlu",
]

DATASET_LABELS = {
    "medqa": "MedQA",
    "medmcqa": "MedMCQA",
    "pubmedqa": "PubMedQA",
    "medcalc_bench": "MedCalc-Bench",
    "medexpqa": "MedExpQA",
    "mmlu": "MMLU medical",
}

ALIASES = {
    "medcalc": "medcalc_bench",
    "medcalc-bench": "medcalc_bench",
    "medcalc_bench": "medcalc_bench",
    "mmlu_medical": "mmlu",
    "mmlu medical": "mmlu",
    "mmlu-medical": "mmlu",
}


def norm_dataset(x: str) -> str:
    s = str(x).strip().lower().replace(" ", "_")
    return ALIASES.get(s, s)


def to_percent(s: pd.Series) -> pd.Series:
    v = pd.to_numeric(s, errors="coerce")
    if v.dropna().empty:
        return v
    if float(v.dropna().max()) <= 1.5:
        v = v * 100.0
    return v


def _pick_col(df: pd.DataFrame, aliases: list[str]) -> str | None:
    """Return the first matching column, case-insensitive and punctuation-tolerant."""
    def key(x: str) -> str:
        return re.sub(r"[^a-z0-9]+", "", str(x).strip().lower())

    lookup = {key(c): c for c in df.columns}
    for alias in aliases:
        k = key(alias)
        if k in lookup:
            return lookup[k]
    return None


def load_matrix(path: Path) -> pd.DataFrame:
    """
    Read the frozen Phase-04 CSV.

    Expected schema:
        dataset, n, <7 model columns>

    Rows are the six datasets; model accuracies are stored as proportions (0-1).
    """
    if not path.exists():
        raise FileNotFoundError(f"Input file not found: {path}")

    df = pd.read_csv(path)

    expected_columns = ["dataset", "n"] + [
        "MediPhi-Instruct-3.8B",
        "Phi-3.5-mini-instruct-3.8B",
        "Llama3.1-Aloe-Beta-8B",
        "Meta-Llama-3.1-8B-Instruct",
        "MedGemma-27B-Text-IT",
        "Muse-Glimmer-30B",
        "Qwen3.8-27B",
    ]
    if list(df.columns) != expected_columns:
        raise ValueError(
            "Unexpected Phase-04 CSV schema.\n"
            f"Expected columns: {expected_columns}\n"
            f"Found columns:    {list(df.columns)}"
        )

    if set(df["dataset"]) != set(DATASET_ORDER):
        raise ValueError(
            "Unexpected dataset set in Phase-04 CSV.\n"
            f"Expected: {DATASET_ORDER}\n"
            f"Found:    {df['dataset'].tolist()}"
        )

    df = df.set_index("dataset")

    # Transpose so rows = models, columns = datasets.
    mat = df[MODEL_ORDER].T
    mat = mat.loc[MODEL_ORDER, DATASET_ORDER].astype(float) * 100.0

    if mat.isna().any().any():
        raise ValueError("Accuracy matrix contains missing or non-numeric values.")
    if ((mat < 0) | (mat > 100)).any().any():
        raise ValueError("Accuracy values fall outside the expected 0-100% range.")

    return mat

def style_axes(ax: plt.Axes) -> None:
    ax.tick_params(axis="both", which="both", length=0)
    for spine in ax.spines.values():
        spine.set_visible(False)


def draw_heatmap(mat: pd.DataFrame, bw: bool) -> plt.Figure:
    # Approximate double-column width; intentionally no figure title.
    fig, ax = plt.subplots(figsize=(7.2, 5.0))
    values = mat.to_numpy()

    cmap = "Greys" if bw else "viridis"
    im = ax.imshow(values, cmap=cmap, vmin=40, vmax=95, aspect="auto")

    ax.set_xticks(np.arange(len(DATASET_ORDER)))
    ax.set_xticklabels([DATASET_LABELS[d] for d in DATASET_ORDER], rotation=35, ha="right")
    ax.set_yticks(np.arange(len(MODEL_ORDER)))
    ax.set_yticklabels([MODEL_LABELS[m] for m in MODEL_ORDER])

    # White minor-grid lines separate cells and remain clear in B/W.
    ax.set_xticks(np.arange(-0.5, len(DATASET_ORDER), 1), minor=True)
    ax.set_yticks(np.arange(-0.5, len(MODEL_ORDER), 1), minor=True)
    ax.grid(which="minor", linewidth=1.1)
    style_axes(ax)

    # Cell annotations ensure the figure never relies on colour alone.
    midpoint = (40 + 95) / 2
    for i in range(values.shape[0]):
        for j in range(values.shape[1]):
            val = values[i, j]
            text_colour = "white" if (val < midpoint if bw else val < 67) else "black"
            ax.text(j, i, f"{val:.1f}", ha="center", va="center", fontsize=8.2, color=text_colour)

    cbar = fig.colorbar(im, ax=ax, fraction=0.036, pad=0.025)
    cbar.set_label("Accuracy (%)")
    cbar.outline.set_linewidth(0.6)

    ax.set_xlabel("Benchmark")
    ax.set_ylabel("Model")
    fig.subplots_adjust(left=0.29, right=0.91, bottom=0.22, top=0.98)
    return fig


def save_all(fig: plt.Figure, outdir: Path, stem: str) -> None:
    outdir.mkdir(parents=True, exist_ok=True)
    fig.savefig(outdir / f"{stem}.pdf", bbox_inches="tight")
    fig.savefig(outdir / f"{stem}.eps", bbox_inches="tight")
    fig.savefig(outdir / f"{stem}.png", dpi=600, bbox_inches="tight")
    fig.savefig(
        outdir / f"{stem}.tiff",
        dpi=600,
        bbox_inches="tight",
        pil_kwargs={"compression": "tiff_lzw"},
    )


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--root", type=Path, default=Path(__file__).resolve().parents[1])
    parser.add_argument(
        "--input",
        type=Path,
        default=None,
        help="Phase-04 dataset-level accuracy CSV (long or wide format).",
    )
    parser.add_argument("--outdir", type=Path, default=None)
    args = parser.parse_args()

    input_path = args.input or (args.root / "data" / "accuracy_by_dataset.csv")
    if not input_path.is_absolute():
        input_path = args.root / input_path
    outdir = args.outdir or (args.root / "manuscript" / "figures")
    if not outdir.is_absolute():
        outdir = args.root / outdir

    mat = load_matrix(input_path)

    for bw, suffix in [(False, "colour"), (True, "bw")]:
        fig = draw_heatmap(mat, bw=bw)
        save_all(fig, outdir, f"Figure1_{suffix}")
        plt.close(fig)

    print(f"Input: {input_path}")
    print(f"Outputs: {outdir}")
    print("Created Figure 1 in PDF/EPS/TIFF/PNG, colour and B/W, with no embedded title/caption.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
