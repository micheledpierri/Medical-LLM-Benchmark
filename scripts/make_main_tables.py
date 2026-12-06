#!/usr/bin/env python3
"""
Create the four main-paper tables for the Medical LLM manuscript as native Word tables.

Primary output:
    Main_Paper_Tables.docx

Additional reproducibility outputs:
    Table1_model_overall.csv
    Table2_dataset_performance.csv
    Table3_matched_comparisons.csv
    Table4_scale_association.csv
    Table_captions.txt

The DOCX contains editable native Word tables, not images.
Table captions are placed as ordinary text immediately before each table so they
can be copied or moved into the final manuscript as required by the journal.

Table 2 requires the Phase-04 model-by-dataset accuracy CSV used by
figure1_heatmap.py. Long and wide input formats are both accepted.

Default project root:
    <repository root>
"""

from __future__ import annotations

import argparse
from pathlib import Path

import pandas as pd
from docx import Document
from docx.enum.section import WD_ORIENT
from docx.enum.table import WD_CELL_VERTICAL_ALIGNMENT, WD_TABLE_ALIGNMENT
from docx.enum.text import WD_ALIGN_PARAGRAPH
from docx.oxml import OxmlElement
from docx.oxml.ns import qn
from docx.shared import Cm, Pt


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
    "MedGemma-27B-Text-IT": "MedGemma 27B Text IT",
    "Llama3.1-Aloe-Beta-8B": "Llama3.1-Aloe-Beta 8B",
    "Meta-Llama-3.1-8B-Instruct": "Meta-Llama 3.1 8B Instruct",
    "MediPhi-Instruct-3.8B": "MediPhi-Instruct 3.8B",
    "Phi-3.5-mini-instruct-3.8B": "Phi-3.5 mini instruct 3.8B",
}

DATASET_ORDER = ["medqa", "medmcqa", "pubmedqa", "medcalc_bench", "medexpqa", "mmlu"]
DATASET_LABELS = {
    "medqa": "MedQA",
    "medmcqa": "MedMCQA",
    "pubmedqa": "PubMedQA",
    "medcalc_bench": "MedCalc-Bench",
    "medexpqa": "MedExpQA",
    "mmlu": "MMLU medical",
}

TABLE1 = pd.DataFrame([
    ("Muse-Glimmer 30B", "General-purpose", 27.8, "81.16 (79.58-82.64)", "0 (0.00)", "5.736"),
    ("Qwen3.8 27B", "General-purpose", 27.0, "80.88 (79.29-82.37)", "191 (7.64)", "8.312"),
    ("MedGemma 27B Text IT", "Medical", 27.0, "69.96 (68.13-71.73)", "8 (0.32)", "16.168"),
    ("Llama3.1-Aloe-Beta 8B", "Medical", 8.0, "56.88 (54.93-58.81)", "48 (1.92)", "0.185"),
    ("Meta-Llama 3.1 8B Instruct", "General-purpose", 8.0, "54.96 (53.00-56.90)", "3 (0.12)", "0.183"),
    ("MediPhi-Instruct 3.8B", "Medical", 3.8, "50.12 (48.16-52.08)", "0 (0.00)", "0.174"),
    ("Phi-3.5 mini instruct 3.8B", "General-purpose", 3.8, "49.44 (47.48-51.40)", "3 (0.12)", "0.187"),
], columns=[
    "Model", "Class", "Text-LM parameters, B", "Accuracy, % (95% CI)", "Invalid, n (%)", "Median latency, s"
])

TABLE3 = pd.DataFrame([
    ("MediPhi-Instruct 3.8B vs Phi-3.5 mini 3.8B", "50.12 vs 49.44", "+0.68 (-0.68 to +2.04)", "155 / 138", "0.3499", "0.3499"),
    ("Llama3.1-Aloe-Beta 8B vs Meta-Llama 3.1 8B", "56.88 vs 54.96", "+1.92 (+0.60 to +3.24)", "164 / 116", "0.0049", "0.0098"),
], columns=[
    "Prespecified comparison", "Accuracy, %", "Paired difference, pp (95% CI)",
    "Medical-only / general-only correct", "Exact McNemar p", "Holm-adjusted p"
])

TABLE4 = pd.DataFrame([
    ("Overall", 2500, 0.973, 0.0032, 0.909, "33.49"),
    ("MedQA", 460, 0.973, 0.0032, 0.980, "41.47"),
    ("MedMCQA", 460, 0.973, 0.0032, 0.951, "29.03"),
    ("PubMedQA", 460, 0.294, 0.5111, 0.060, "4.18"),
    ("MedCalc-Bench", 460, 0.973, 0.0032, 0.827, "65.50"),
    ("MedExpQA", 200, 0.624, 0.1460, 0.481, "34.15"),
    ("MMLU medical", 460, 0.918, 0.0063, 0.939, "26.99"),
], columns=[
    "Analysis", "N items", "Spearman rho", "Exact p", "Size-only R-squared", "Slope, pp per +1 log10(B)"
])

CAPTIONS = {
    1: "Characteristics and overall benchmark performance of the seven evaluable models.",
    2: "Accuracy of the seven evaluable models across the six medical benchmark datasets.",
    3: "Prespecified paired comparisons between medical-specialized and general-purpose models.",
    4: "Association between audited text-language-model scale and benchmark accuracy overall and by dataset.",
}


def norm_dataset(x: str) -> str:
    s = str(x).strip().lower().replace(" ", "_")
    aliases = {
        "medcalc": "medcalc_bench", "medcalc-bench": "medcalc_bench",
        "mmlu_medical": "mmlu", "mmlu-medical": "mmlu",
    }
    return aliases.get(s, s)


def to_percent(series: pd.Series) -> pd.Series:
    v = pd.to_numeric(series, errors="coerce")
    if not v.dropna().empty and float(v.dropna().max()) <= 1.5:
        v *= 100.0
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


def load_table2(path: Path) -> pd.DataFrame:
    """
    Read the frozen Phase-04 CSV.

    Expected schema:
        dataset, n, <7 model columns>

    Rows are the six datasets; model accuracies are stored as proportions (0-1).
    """
    if not path.exists():
        raise FileNotFoundError(f"Dataset-level accuracy file not found: {path}")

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
    mat = df[MODEL_ORDER].T
    mat = mat.loc[MODEL_ORDER, DATASET_ORDER].astype(float) * 100.0

    if mat.isna().any().any():
        raise ValueError("Accuracy matrix contains missing or non-numeric values.")

    out = mat.copy()
    out.index = [MODEL_LABELS[m] for m in out.index]
    out.columns = [DATASET_LABELS[d] for d in out.columns]
    out = out.reset_index().rename(columns={"index": "Model"})
    for c in out.columns[1:]:
        out[c] = out[c].map(lambda x: f"{float(x):.2f}")
    return out

def set_cell_shading(cell, fill: str) -> None:
    tc_pr = cell._tc.get_or_add_tcPr()
    shd = OxmlElement("w:shd")
    shd.set(qn("w:fill"), fill)
    tc_pr.append(shd)


def set_repeat_table_header(row) -> None:
    tr_pr = row._tr.get_or_add_trPr()
    tbl_header = OxmlElement("w:tblHeader")
    tbl_header.set(qn("w:val"), "true")
    tr_pr.append(tbl_header)


def add_native_table(doc: Document, df: pd.DataFrame) -> None:
    table = doc.add_table(rows=1, cols=len(df.columns))
    table.alignment = WD_TABLE_ALIGNMENT.CENTER
    table.style = "Table Grid"
    hdr = table.rows[0]
    set_repeat_table_header(hdr)
    for j, col in enumerate(df.columns):
        cell = hdr.cells[j]
        cell.text = str(col)
        cell.vertical_alignment = WD_CELL_VERTICAL_ALIGNMENT.CENTER
        set_cell_shading(cell, "E7E6E6")
        for p in cell.paragraphs:
            for r in p.runs:
                r.bold = True
                r.font.size = Pt(8)

    for _, row in df.iterrows():
        cells = table.add_row().cells
        for j, value in enumerate(row):
            cells[j].text = str(value)
            cells[j].vertical_alignment = WD_CELL_VERTICAL_ALIGNMENT.CENTER
            for p in cells[j].paragraphs:
                for r in p.runs:
                    r.font.size = Pt(8)
    doc.add_paragraph()


def configure_doc(doc: Document) -> None:
    sec = doc.sections[0]
    sec.orientation = WD_ORIENT.LANDSCAPE
    sec.page_width, sec.page_height = sec.page_height, sec.page_width
    sec.top_margin = Cm(1.5)
    sec.bottom_margin = Cm(1.5)
    sec.left_margin = Cm(1.5)
    sec.right_margin = Cm(1.5)
    styles = doc.styles
    styles["Normal"].font.name = "Arial"
    styles["Normal"].font.size = Pt(9)


def add_caption(doc: Document, number: int) -> None:
    p = doc.add_paragraph()
    p.alignment = WD_ALIGN_PARAGRAPH.LEFT
    r = p.add_run(f"Table {number}. {CAPTIONS[number]}")
    r.bold = True
    r.font.name = "Arial"
    r.font.size = Pt(9)


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--root", type=Path, default=Path(__file__).resolve().parents[1])
    parser.add_argument("--dataset-input", type=Path, default=None,
                        help="Phase-04 model-by-dataset accuracy CSV, identical to Figure 1 input.")
    parser.add_argument("--outdir", type=Path, default=None)
    args = parser.parse_args()

    dataset_input = args.dataset_input or (args.root / "data" / "accuracy_by_dataset.csv")
    if not dataset_input.is_absolute():
        dataset_input = args.root / dataset_input
    outdir = args.outdir or (args.root / "manuscript" / "tables")
    if not outdir.is_absolute():
        outdir = args.root / outdir
    outdir.mkdir(parents=True, exist_ok=True)

    table2 = load_table2(dataset_input)

    tables = {1: TABLE1.copy(), 2: table2, 3: TABLE3.copy(), 4: TABLE4.copy()}
    csv_names = {
        1: "Table1_model_overall.csv",
        2: "Table2_dataset_performance.csv",
        3: "Table3_matched_comparisons.csv",
        4: "Table4_scale_association.csv",
    }
    for n, df in tables.items():
        df.to_csv(outdir / csv_names[n], index=False, encoding="utf-8-sig")

    doc = Document()
    configure_doc(doc)
    for n in range(1, 5):
        add_caption(doc, n)
        add_native_table(doc, tables[n])
        if n < 4:
            doc.add_page_break()

    docx_path = outdir / "Main_Paper_Tables.docx"
    doc.save(docx_path)

    captions_path = outdir / "Table_captions.txt"
    captions_path.write_text(
        "\n\n".join(f"Table {n}. {CAPTIONS[n]}" for n in range(1, 5)) + "\n",
        encoding="utf-8",
    )

    print(f"Dataset-level input: {dataset_input}")
    print(f"DOCX: {docx_path}")
    print(f"CSV + captions: {outdir}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
