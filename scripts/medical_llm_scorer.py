#!/usr/bin/env python3
"""Offline scorer for the Glimmer medical benchmark runner.

Inference results are joined to the separate answer key by question_id. MedCalc
items are scored with the source dataset's inclusive Lower/Upper Limit fields.
"""

from __future__ import annotations

import argparse
import collections
import csv
import datetime as dt
import json
import math
import re
import statistics
import sys
import unicodedata
from pathlib import Path
from typing import Any, Iterable


SCORER_VERSION = "1.0.0"
NUMBER_RE = re.compile(r"[-+]?(?:\d+(?:[.,]\d*)?|[.,]\d+)(?:[eE][-+]?\d+)?")
DATE_RE = re.compile(
    r"(?:\d{4}[/-]\d{1,2}[/-]\d{1,2}|\d{1,2}[/-]\d{1,2}[/-]\d{2,4})"
)


def read_jsonl(path: Path) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    with path.open("r", encoding="utf-8-sig") as handle:
        for line_number, line in enumerate(handle, 1):
            if not line.strip():
                continue
            try:
                row = json.loads(line)
            except json.JSONDecodeError as exc:
                raise ValueError(f"JSON non valido in {path}, riga {line_number}: {exc}") from exc
            if not isinstance(row, dict):
                raise ValueError(f"Record non-oggetto in {path}, riga {line_number}")
            rows.append(row)
    return rows


def write_jsonl(path: Path, rows: Iterable[dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="\n") as handle:
        for row in rows:
            handle.write(json.dumps(row, ensure_ascii=False, separators=(",", ":")) + "\n")


def text(value: Any) -> str:
    return "" if value is None else str(value)


def normalize_exact(value: Any) -> str:
    normalized = unicodedata.normalize("NFKC", text(value)).strip().casefold()
    return " ".join(normalized.split())


def parse_number(value: Any) -> float | None:
    match = NUMBER_RE.search(text(value).strip())
    if not match:
        return None
    token = match.group(0)
    if "," in token and "." not in token:
        token = token.replace(",", ".")
    elif "," in token and "." in token:
        token = token.replace(",", "")
    try:
        number = float(token)
    except ValueError:
        return None
    return number if math.isfinite(number) else None


def parse_date(value: Any) -> dt.date | None:
    raw = unicodedata.normalize("NFKC", text(value)).strip()
    candidates = [raw]
    match = DATE_RE.search(raw)
    if match and match.group(0) != raw:
        candidates.append(match.group(0))
    formats = (
        "%m/%d/%Y",
        "%m/%d/%y",
        "%m-%d-%Y",
        "%m-%d-%y",
        "%Y-%m-%d",
        "%Y/%m/%d",
        "%B %d, %Y",
        "%b %d, %Y",
    )
    for candidate in candidates:
        for fmt in formats:
            try:
                return dt.datetime.strptime(candidate.strip(), fmt).date()
            except ValueError:
                pass
    return None


def unique_map(rows: Iterable[dict[str, Any]], key: str, label: str) -> dict[str, dict[str, Any]]:
    result: dict[str, dict[str, Any]] = {}
    for row in rows:
        identifier = text(row.get(key)).strip()
        if not identifier:
            raise ValueError(f"{label}: record senza {key}")
        if identifier in result:
            raise ValueError(f"{label}: {key} duplicato: {identifier}")
        result[identifier] = row
    return result


def latest_predictions(rows: Iterable[dict[str, Any]]) -> tuple[list[dict[str, Any]], int]:
    latest: dict[str, dict[str, Any]] = {}
    duplicates = 0
    for row in rows:
        identifier = text(row.get("question_id")).strip()
        if not identifier:
            raise ValueError("Predizione senza question_id")
        if identifier in latest:
            duplicates += 1
        latest[identifier] = row
    return list(latest.values()), duplicates


def load_medcalc(path: Path) -> dict[str, dict[str, str]]:
    with path.open("r", encoding="utf-8-sig", newline="") as handle:
        reader = csv.DictReader(handle)
        required = {
            "Row Number",
            "Calculator Name",
            "Category",
            "Output Type",
            "Ground Truth Answer",
            "Lower Limit",
            "Upper Limit",
        }
        missing = required.difference(reader.fieldnames or [])
        if missing:
            raise ValueError("MedCalc CSV privo dei campi: " + ", ".join(sorted(missing)))
        rows = list(reader)
    return unique_map(rows, "Row Number", "MedCalc CSV")


def wilson_interval(correct: int, total: int, z: float = 1.959963984540054) -> tuple[float, float]:
    if total == 0:
        return (math.nan, math.nan)
    p = correct / total
    denominator = 1 + z * z / total
    centre = (p + z * z / (2 * total)) / denominator
    margin = z * math.sqrt((p * (1 - p) + z * z / (4 * total)) / total) / denominator
    return max(0.0, centre - margin), min(1.0, centre + margin)


def percentile(values: list[float], fraction: float) -> float | None:
    if not values:
        return None
    ordered = sorted(values)
    position = (len(ordered) - 1) * fraction
    lower = math.floor(position)
    upper = math.ceil(position)
    if lower == upper:
        return ordered[lower]
    weight = position - lower
    return ordered[lower] * (1 - weight) + ordered[upper] * weight


def score_medcalc(prediction: Any, raw: dict[str, str]) -> tuple[bool, str, dict[str, Any]]:
    output_type = normalize_exact(raw.get("Output Type"))
    details: dict[str, Any] = {
        "calculator_name": raw.get("Calculator Name"),
        "calculator_category": raw.get("Category"),
        "output_type": output_type,
        "lower_limit": raw.get("Lower Limit"),
        "upper_limit": raw.get("Upper Limit"),
    }
    if output_type in {"integer", "decimal"}:
        parsed = parse_number(prediction)
        lower = parse_number(raw.get("Lower Limit"))
        upper = parse_number(raw.get("Upper Limit"))
        details["parsed_numeric_answer"] = parsed
        if parsed is None or lower is None or upper is None:
            return False, "medcalc_numeric_range", details
        return lower <= parsed <= upper, "medcalc_numeric_range", details
    if output_type == "date":
        parsed = parse_date(prediction)
        lower = parse_date(raw.get("Lower Limit"))
        upper = parse_date(raw.get("Upper Limit"))
        details["parsed_date_answer"] = parsed.isoformat() if parsed else None
        if parsed is None or lower is None or upper is None:
            return False, "medcalc_date_range", details
        return lower <= parsed <= upper, "medcalc_date_range", details
    return False, "medcalc_unsupported_output_type", details


def score_rows(
    predictions: list[dict[str, Any]],
    answer_key: dict[str, dict[str, Any]],
    records: dict[str, dict[str, Any]],
    medcalc: dict[str, dict[str, str]],
) -> list[dict[str, Any]]:
    scored: list[dict[str, Any]] = []
    for prediction in predictions:
        question_id = text(prediction.get("question_id")).strip()
        key = answer_key.get(question_id)
        record = records.get(question_id)
        if key is None or record is None:
            raise ValueError(f"Gold answer o record mancante per {question_id}")
        dataset = text(key.get("dataset") or prediction.get("dataset")).strip()
        parsed_answer = prediction.get("parsed_answer")
        response_valid = (
            prediction.get("status") == "ok"
            and prediction.get("parse_status") == "valid"
            and parsed_answer is not None
        )
        method = "exact_normalized"
        details: dict[str, Any] = {}
        if not response_valid:
            correct = False
            method = "invalid_response"
        elif dataset == "medcalc_bench":
            source_id = text(record.get("source_id")).strip()
            raw = medcalc.get(source_id)
            if raw is None:
                raise ValueError(f"MedCalc Row Number mancante per source_id={source_id}")
            correct, method, details = score_medcalc(parsed_answer, raw)
        else:
            correct = normalize_exact(parsed_answer) == normalize_exact(key.get("gold_answer"))

        item = {
            "question_id": question_id,
            "dataset": dataset,
            "language": record.get("language") or prediction.get("language"),
            "specialty": record.get("specialty"),
            "status": prediction.get("status"),
            "finish_reason": prediction.get("finish_reason"),
            "parse_status": prediction.get("parse_status"),
            "parsed_answer": parsed_answer,
            "gold_answer": key.get("gold_answer"),
            "correct": correct,
            "scoring_method": method,
            "latency_seconds": prediction.get("latency_seconds"),
            "usage": prediction.get("usage"),
        }
        item.update(details)
        scored.append(item)
    return scored


def group_summary(rows: list[dict[str, Any]], field: str) -> dict[str, dict[str, Any]]:
    groups: dict[str, list[dict[str, Any]]] = collections.defaultdict(list)
    for row in rows:
        groups[text(row.get(field)) or "unknown"].append(row)
    result: dict[str, dict[str, Any]] = {}
    for name in sorted(groups):
        members = groups[name]
        correct = sum(bool(row["correct"]) for row in members)
        low, high = wilson_interval(correct, len(members))
        result[name] = {
            "n": len(members),
            "correct": correct,
            "accuracy": correct / len(members),
            "wilson_95_low": low,
            "wilson_95_high": high,
            "invalid": sum(row.get("scoring_method") == "invalid_response" for row in members),
        }
    return result


def build_summary(
    scored: list[dict[str, Any]], prediction_duplicates: int, prediction_path: Path
) -> dict[str, Any]:
    by_dataset = group_summary(scored, "dataset")
    by_language = group_summary(scored, "language")
    total = len(scored)
    correct = sum(bool(row["correct"]) for row in scored)
    low, high = wilson_interval(correct, total)
    macro = statistics.mean(item["accuracy"] for item in by_dataset.values()) if by_dataset else None
    latencies = [
        float(row["latency_seconds"])
        for row in scored
        if isinstance(row.get("latency_seconds"), (int, float))
    ]
    token_rates: list[float] = []
    for row in scored:
        usage = row.get("usage")
        latency = row.get("latency_seconds")
        if isinstance(usage, dict) and isinstance(latency, (int, float)) and latency > 0:
            completion = usage.get("completion_tokens")
            if isinstance(completion, (int, float)):
                token_rates.append(float(completion) / float(latency))
    return {
        "scorer_version": SCORER_VERSION,
        "predictions": str(prediction_path),
        "n": total,
        "correct": correct,
        "pooled_accuracy": correct / total if total else None,
        "pooled_wilson_95_low": low,
        "pooled_wilson_95_high": high,
        "macro_dataset_accuracy": macro,
        "invalid": sum(row.get("scoring_method") == "invalid_response" for row in scored),
        "prediction_duplicate_rows": prediction_duplicates,
        "latency_seconds_median": statistics.median(latencies) if latencies else None,
        "latency_seconds_p90": percentile(latencies, 0.90),
        "completion_tokens_per_second_median_end_to_end": (
            statistics.median(token_rates) if token_rates else None
        ),
        "by_dataset": by_dataset,
        "by_language": by_language,
    }


def percent(value: float | None) -> str:
    return "NA" if value is None or math.isnan(value) else f"{100 * value:.1f}%"


def markdown_report(summary: dict[str, Any]) -> str:
    lines = [
        "# Medical LLM benchmark score",
        "",
        f"- Questions: {summary['n']}",
        f"- Correct: {summary['correct']}",
        f"- Pooled accuracy: {percent(summary['pooled_accuracy'])}",
        f"- Macro dataset accuracy: {percent(summary['macro_dataset_accuracy'])}",
        f"- Invalid responses: {summary['invalid']}",
        f"- Median latency: {summary['latency_seconds_median']:.3f} s"
        if summary["latency_seconds_median"] is not None
        else "- Median latency: NA",
        "",
        "## By dataset",
        "",
        "| Dataset | N | Correct | Accuracy | Wilson 95% CI | Invalid |",
        "|---|---:|---:|---:|---:|---:|",
    ]
    for name, item in summary["by_dataset"].items():
        interval = f"{percent(item['wilson_95_low'])}–{percent(item['wilson_95_high'])}"
        lines.append(
            f"| {name} | {item['n']} | {item['correct']} | {percent(item['accuracy'])} | "
            f"{interval} | {item['invalid']} |"
        )
    lines.extend(
        [
            "",
            "MedCalc integer/decimal items use the inclusive Lower Limit–Upper Limit range from the raw CSV. "
            "Date items use the corresponding inclusive date range. Other datasets use normalized exact match.",
            "",
        ]
    )
    return "\n".join(lines)


def score_command(args: argparse.Namespace) -> None:
    prediction_path = Path(args.predictions)
    prediction_rows, duplicates = latest_predictions(read_jsonl(prediction_path))
    answer_key = unique_map(read_jsonl(Path(args.answer_key)), "id", "Answer key")
    records = unique_map(read_jsonl(Path(args.records)), "id", "Records")
    medcalc = load_medcalc(Path(args.medcalc_raw))
    scored = score_rows(prediction_rows, answer_key, records, medcalc)
    summary = build_summary(scored, duplicates, prediction_path)

    prefix = Path(args.output_prefix)
    scored_path = Path(str(prefix) + ".scored.jsonl")
    summary_path = Path(str(prefix) + ".summary.json")
    report_path = Path(str(prefix) + ".report.md")
    write_jsonl(scored_path, scored)
    summary_path.parent.mkdir(parents=True, exist_ok=True)
    summary_path.write_text(
        json.dumps(summary, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )
    report_path.write_text(markdown_report(summary), encoding="utf-8")

    print(f"Scored: {summary['correct']}/{summary['n']} ({percent(summary['pooled_accuracy'])})")
    print(f"Macro dataset accuracy: {percent(summary['macro_dataset_accuracy'])}")
    print(f"Invalid responses: {summary['invalid']}")
    print(f"Written: {scored_path}")
    print(f"Written: {summary_path}")
    print(f"Written: {report_path}")


def parser() -> argparse.ArgumentParser:
    root = argparse.ArgumentParser(description="Score offline medical LLM predictions.")
    root.add_argument("--predictions", required=True)
    root.add_argument("--answer-key", default="data/processed/answer_key.jsonl")
    root.add_argument("--records", default="data/processed/records.jsonl")
    root.add_argument(
        "--medcalc-raw", default="data/raw/medcalc_bench/test_test_data.csv"
    )
    root.add_argument("--output-prefix", required=True)
    root.set_defaults(func=score_command)
    return root


def main() -> int:
    args = parser().parse_args()
    try:
        args.func(args)
        return 0
    except (FileNotFoundError, ValueError, OSError) as exc:
        print(f"ERRORE: {exc}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
