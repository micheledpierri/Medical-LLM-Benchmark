#!/usr/bin/env python3
"""
build_confirmatory_2500_fixed.py

Versione corretta:
- il batch smoke da 12 può essere contenuto nel pilot da 300;
- il confirmatory sample esclude l'UNIONE di pilot e smoke;
- se smoke ⊂ pilot, gli esclusi unici restano 300;
- nessun requisito artificiale di disgiunzione pilot-smoke.

Eseguire da:
    <repository root>
"""

from __future__ import annotations

import collections
import datetime as dt
import hashlib
import json
import random
from pathlib import Path
from typing import Any, Iterable

SEED = 20260822
PRESET_NAME = "medical_confirmatory_2500_v1"

QUESTIONS = Path("data/processed/questions.jsonl")
PILOT = Path("data/batches/glimmer_medical_rapid_v1.jsonl")
SMOKE = Path("data/batches/qwen_smoke_12.jsonl")
OUTPUT = Path("data/batches/medical_confirmatory_2500_v1.jsonl")
META = Path("data/batches/medical_confirmatory_2500_v1.meta.json")

TARGETS = {
    "medqa": 460,
    "medmcqa": 460,
    "pubmedqa": 460,
    "medcalc_bench": 460,
    "medexpqa": 200,
    "mmlu": 460,
}

MEDEXP_TARGETS = {"en": 100, "it": 100}

MMLU_SUBJECTS = [
    "anatomy",
    "clinical_knowledge",
    "college_medicine",
    "medical_genetics",
    "professional_medicine",
    "college_biology",
]

MMLU_TARGETS = {
    "anatomy": 77,
    "clinical_knowledge": 77,
    "college_medicine": 77,
    "medical_genetics": 77,
    "professional_medicine": 76,
    "college_biology": 76,
}

ALIASES = {
    "medqa_usmle": "medqa",
    "medqa-usmle": "medqa",
    "medmcqa_validation": "medmcqa",
    "pubmed_qa": "pubmedqa",
    "pqal": "pubmedqa",
    "medcalc-bench": "medcalc_bench",
    "medcalc_bench_verified": "medcalc_bench",
    "medcalc-bench-verified": "medcalc_bench",
    "medexp_qa": "medexpqa",
}


def norm(value: Any) -> str:
    return str(value or "").strip().lower().replace("-", "_").replace(" ", "_")


def first_value(record: dict[str, Any], keys: Iterable[str]) -> Any:
    for key in keys:
        if key in record and record[key] not in (None, "", [], {}):
            return record[key]
    meta = record.get("metadata")
    if isinstance(meta, dict):
        for key in keys:
            if key in meta and meta[key] not in (None, "", [], {}):
                return meta[key]
    return None


def rid(record: dict[str, Any]) -> str:
    value = first_value(record, ("id", "question_id", "uid", "record_id"))
    if value is not None:
        return str(value)
    canonical = json.dumps(record, ensure_ascii=False, sort_keys=True).encode("utf-8")
    return "sha256:" + hashlib.sha256(canonical).hexdigest()[:24]


def dataset(record: dict[str, Any]) -> str:
    name = norm(first_value(record, ("dataset", "dataset_name", "source")))
    return ALIASES.get(name, name)


def language(record: dict[str, Any]) -> str:
    return norm(first_value(record, ("language", "lang"))) or "unknown"


def mmlu_subject(record: dict[str, Any]) -> str:
    return norm(first_value(record, ("subject", "subset", "config", "specialty", "category")))


def read_jsonl(path: Path) -> list[dict[str, Any]]:
    if not path.exists():
        raise FileNotFoundError(f"File non trovato: {path}")
    rows = []
    with path.open("r", encoding="utf-8-sig") as f:
        for i, line in enumerate(f, 1):
            if not line.strip():
                continue
            obj = json.loads(line)
            if not isinstance(obj, dict):
                raise ValueError(f"{path}: riga {i} non è un oggetto JSON")
            rows.append(obj)
    return rows


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for block in iter(lambda: f.read(1024 * 1024), b""):
            h.update(block)
    return h.hexdigest()


def choose(rng: random.Random, candidates: list[dict[str, Any]], n: int, label: str):
    if len(candidates) < n:
        raise ValueError(
            f"{label}: richiesti {n} item ma disponibili solo {len(candidates)} "
            "dopo esclusione pilot/smoke."
        )
    ordered = sorted(candidates, key=rid)
    return rng.sample(ordered, n)


def main() -> None:
    if OUTPUT.exists() or META.exists():
        raise FileExistsError(
            f"{OUTPUT} o {META} esiste già. "
            "Per proteggere il freeze lo script non sovrascrive file esistenti."
        )

    questions = read_jsonl(QUESTIONS)
    pilot = read_jsonl(PILOT)
    smoke = read_jsonl(SMOKE)

    q_ids = [rid(x) for x in questions]
    if len(q_ids) != len(set(q_ids)):
        raise ValueError("questions.jsonl contiene ID duplicati.")

    pilot_ids = {rid(x) for x in pilot}
    smoke_ids = {rid(x) for x in smoke}

    pilot_smoke_overlap = pilot_ids & smoke_ids
    smoke_only = smoke_ids - pilot_ids

    # Esclusione corretta: unione dei due insiemi.
    excluded_ids = pilot_ids | smoke_ids
    remaining = [x for x in questions if rid(x) not in excluded_ids]

    rng = random.Random(SEED)
    selected: list[dict[str, Any]] = []

    for name in ("medqa", "medmcqa", "pubmedqa", "medcalc_bench"):
        pool = [x for x in remaining if dataset(x) == name]
        selected.extend(choose(rng, pool, TARGETS[name], name))

    for lang, target in MEDEXP_TARGETS.items():
        pool = [
            x for x in remaining
            if dataset(x) == "medexpqa" and language(x) == lang
        ]
        selected.extend(choose(rng, pool, target, f"medexpqa/{lang}"))

    for subject in MMLU_SUBJECTS:
        pool = [
            x for x in remaining
            if dataset(x) == "mmlu" and mmlu_subject(x) == subject
        ]
        selected.extend(
            choose(rng, pool, MMLU_TARGETS[subject], f"mmlu/{subject}")
        )

    if len(selected) != 2500:
        raise ValueError(f"Numerosità inattesa: {len(selected)} invece di 2500")

    sel_ids = [rid(x) for x in selected]
    if len(sel_ids) != len(set(sel_ids)):
        raise ValueError("Il campione contiene ID duplicati.")

    overlap_pilot = set(sel_ids) & pilot_ids
    overlap_smoke = set(sel_ids) & smoke_ids
    if overlap_pilot or overlap_smoke:
        raise ValueError(
            f"Overlap finale non nullo: pilot={len(overlap_pilot)}, "
            f"smoke={len(overlap_smoke)}"
        )

    rng.shuffle(selected)

    frozen = []
    for order, row in enumerate(selected, 1):
        out = dict(row)
        out["_sample"] = {
            "preset": PRESET_NAME,
            "seed": SEED,
            "order": order,
            "excluded_pilot": "glimmer_medical_rapid_v1.jsonl",
            "excluded_smoke": "qwen_smoke_12.jsonl",
        }
        frozen.append(out)

    OUTPUT.parent.mkdir(parents=True, exist_ok=True)
    with OUTPUT.open("w", encoding="utf-8", newline="\n") as f:
        for row in frozen:
            f.write(json.dumps(row, ensure_ascii=False, separators=(",", ":")) + "\n")

    by_dataset = collections.Counter(dataset(x) for x in frozen)
    medexp_lang = collections.Counter(
        language(x) for x in frozen if dataset(x) == "medexpqa"
    )
    mmlu_counts = collections.Counter(
        mmlu_subject(x) for x in frozen if dataset(x) == "mmlu"
    )

    metadata = {
        "preset": PRESET_NAME,
        "created_at_utc": dt.datetime.now(dt.timezone.utc).isoformat(),
        "seed": SEED,
        "n": len(frozen),
        "source_questions_path": str(QUESTIONS),
        "source_questions_sha256": sha256_file(QUESTIONS),
        "pilot_path": str(PILOT),
        "pilot_sha256": sha256_file(PILOT),
        "pilot_n": len(pilot),
        "smoke_path": str(SMOKE),
        "smoke_sha256": sha256_file(SMOKE),
        "smoke_n": len(smoke),
        "pilot_smoke_overlap_n": len(pilot_smoke_overlap),
        "smoke_only_outside_pilot_n": len(smoke_only),
        "unique_excluded_n": len(excluded_ids),
        "output_path": str(OUTPUT),
        "output_sha256": sha256_file(OUTPUT),
        "overlap_with_pilot": 0,
        "overlap_with_smoke": 0,
        "targets": TARGETS,
        "medexpqa_targets": MEDEXP_TARGETS,
        "mmlu_targets": MMLU_TARGETS,
        "actual_by_dataset": dict(sorted(by_dataset.items())),
        "actual_medexpqa_language": dict(sorted(medexp_lang.items())),
        "actual_mmlu_subject": dict(sorted(mmlu_counts.items())),
        "available_after_exclusion_by_dataset": dict(
            sorted(collections.Counter(dataset(x) for x in remaining).items())
        ),
    }

    META.write_text(
        json.dumps(metadata, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )

    print("=== CONFIRMATORY SAMPLE FREEZE ===")
    print(f"Output: {OUTPUT}")
    print(f"N: {len(frozen)}")
    print(f"Seed: {SEED}")
    print(f"SHA256: {metadata['output_sha256']}")
    print(f"Pilot N: {len(pilot_ids)}")
    print(f"Smoke N: {len(smoke_ids)}")
    print(f"Pilot-smoke overlap: {len(pilot_smoke_overlap)}")
    print(f"Smoke outside pilot: {len(smoke_only)}")
    print(f"Unique excluded items: {len(excluded_ids)}")
    print(f"Overlap confirmatory-pilot: {len(overlap_pilot)}")
    print(f"Overlap confirmatory-smoke: {len(overlap_smoke)}")

    print("\nBy dataset:")
    for k, v in sorted(by_dataset.items()):
        print(f"  {k}: {v}")

    print("\nMedExpQA:")
    for k, v in sorted(medexp_lang.items()):
        print(f"  {k}: {v}")

    print("\nMMLU:")
    for k, v in sorted(mmlu_counts.items()):
        print(f"  {k}: {v}")

    print(f"\nMetadata: {META}")


if __name__ == "__main__":
    main()
