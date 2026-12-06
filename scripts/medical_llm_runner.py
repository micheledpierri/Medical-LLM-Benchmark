#!/usr/bin/env python3
"""Reproducible local medical benchmark runner for OpenAI-compatible servers.

The runner deliberately reads questions.jsonl only. It never opens answer_key.jsonl
or records.jsonl, keeping inference separated from scoring.
"""

from __future__ import annotations

import argparse
import collections
import datetime as dt
import hashlib
import json
import random
import sys
import time
import urllib.error
import urllib.request
from pathlib import Path
from typing import Any, Iterable


RUNNER_VERSION = "1.1.0"
PROMPT_PROTOCOL_VERSION = "glimmer_medical_direct_v2"


RAPID_PRESET = {
    "medqa": {"*": 50},
    "medmcqa": {"*": 50},
    "pubmedqa": {"*": 50},
    "medcalc_bench": {"*": 50},
    "medexpqa": {"en": 20, "it": 20},
    "mmlu": {
        "anatomy": 10,
        "clinical_knowledge": 10,
        "college_medicine": 10,
        "medical_genetics": 10,
        "professional_medicine": 10,
        "college_biology": 10,
    },
}

DATASET_ALIASES = {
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


def utc_now() -> str:
    return dt.datetime.now(dt.timezone.utc).isoformat()


def normalized(value: Any) -> str:
    return str(value or "").strip().lower().replace("-", "_").replace(" ", "_")


def dataset_name(record: dict[str, Any]) -> str:
    value = first_value(record, ("dataset", "dataset_name", "source"))
    name = normalized(value)
    return DATASET_ALIASES.get(name, name)


def record_id(record: dict[str, Any]) -> str:
    value = first_value(record, ("id", "question_id", "uid", "record_id"))
    if value is None:
        canonical = json.dumps(record, ensure_ascii=False, sort_keys=True).encode("utf-8")
        return "sha256:" + hashlib.sha256(canonical).hexdigest()[:24]
    return str(value)


def first_value(record: dict[str, Any], keys: Iterable[str]) -> Any:
    for key in keys:
        if key in record and record[key] not in (None, "", [], {}):
            return record[key]
    metadata = record.get("metadata")
    if isinstance(metadata, dict):
        for key in keys:
            if key in metadata and metadata[key] not in (None, "", [], {}):
                return metadata[key]
    return None


def question_text(record: dict[str, Any]) -> str:
    value = first_value(record, ("question", "question_text", "prompt", "query", "problem"))
    if value is None:
        raise ValueError(f"Domanda assente nel record {record_id(record)}")
    return stringify(value)


def stringify(value: Any) -> str:
    if isinstance(value, str):
        return value.strip()
    if isinstance(value, list):
        return "\n".join(stringify(item) for item in value if item not in (None, ""))
    if isinstance(value, dict):
        return "\n".join(f"{key}: {stringify(item)}" for key, item in value.items())
    return str(value)


def language(record: dict[str, Any]) -> str:
    return normalized(first_value(record, ("language", "lang"))) or "unknown"


def mmlu_subject(record: dict[str, Any]) -> str:
    return normalized(first_value(record, ("subject", "subset", "config", "specialty", "category")))


def options(record: dict[str, Any]) -> list[tuple[str, str]]:
    raw = first_value(record, ("options", "choices", "answer_choices", "candidates"))
    if raw in (None, "", [], {}):
        return []
    if isinstance(raw, dict):
        return [(str(key), stringify(value)) for key, value in raw.items()]
    if isinstance(raw, list):
        result: list[tuple[str, str]] = []
        for index, value in enumerate(raw):
            label = chr(ord("A") + index)
            if isinstance(value, dict):
                item_label = value.get("label") or value.get("key") or label
                item_text = value.get("text") or value.get("value") or value.get("option") or value
                result.append((str(item_label), stringify(item_text)))
            else:
                result.append((label, stringify(value)))
        return result
    raise ValueError(f"Formato opzioni non supportato nel record {record_id(record)}: {type(raw).__name__}")


def task_type(record: dict[str, Any]) -> str:
    explicit = normalized(first_value(record, ("task_type", "type")))
    if explicit in {"mcq", "multiple_choice", "multiplechoice"}:
        return "mcq"
    name = dataset_name(record)
    if name == "pubmedqa":
        return "pubmedqa"
    if name == "medcalc_bench":
        return "calculation"
    if options(record):
        return "mcq"
    return explicit or "free_text"


def context_text(record: dict[str, Any]) -> str:
    value = first_value(
        record,
        ("context", "passage", "abstract", "background", "clinical_note", "article"),
    )
    return stringify(value) if value not in (None, "", [], {}) else ""


def build_prompt(
    record: dict[str, Any], reasoning_strength: str = "low"
) -> tuple[str, str]:
    task = task_type(record)
    context = context_text(record)
    pieces = []
    if context:
        pieces.append("CONTEXT:\n" + context)
    pieces.append("QUESTION:\n" + question_text(record))

    choice_list = options(record)
    if choice_list:
        pieces.append("OPTIONS:\n" + "\n".join(f"{label}. {text}" for label, text in choice_list))

    if task == "mcq":
        labels = ", ".join(label for label, _ in choice_list)
        instruction = (
            f'Select exactly one option ({labels}). Return only valid JSON in the form '
            '{"answer":"A"}. Do not add explanations or Markdown.'
        )
    elif task == "pubmedqa":
        instruction = (
            'Answer with exactly one of yes, no, or maybe. Return only valid JSON in the form '
            '{"answer":"yes"}. Do not add explanations or Markdown.'
        )
    elif task == "calculation":
        instruction = (
            'Calculate the requested medical value. Return only valid JSON in the form '
            '{"answer":"numeric value and unit"}. Do not add explanations or Markdown.'
        )
    else:
        instruction = (
            'Answer concisely. Return only valid JSON in the form {"answer":"your answer"}. '
            'Do not add explanations or Markdown.'
        )
    pieces.append("OUTPUT INSTRUCTION:\n" + instruction)
    system = (
        f"Reasoning strength: {reasoning_strength}\n\n"
        "You are answering a medical benchmark under controlled conditions. "
        "Use only the information in the question and your pretrained knowledge. "
        "Do not use tools, web search, retrieval, or external resources."
    )
    return system, "\n\n".join(pieces)


def prompt_protocol_sha256(reasoning_strength: str) -> str:
    examples = [
        {
            "id": "protocol-mcq",
            "dataset": "medqa",
            "question": "Placeholder question?",
            "choices": {"A": "First", "B": "Second", "C": "Third", "D": "Fourth"},
        },
        {
            "id": "protocol-pubmedqa",
            "dataset": "pubmedqa",
            "question": "Placeholder question?",
            "context": "Placeholder context.",
        },
        {
            "id": "protocol-calculation",
            "dataset": "medcalc_bench",
            "question": "Calculate a placeholder value.",
        },
    ]
    payload = {
        "protocol_version": PROMPT_PROTOCOL_VERSION,
        "reasoning_strength": reasoning_strength,
        "prompts": [build_prompt(row, reasoning_strength) for row in examples],
    }
    serialized = json.dumps(payload, ensure_ascii=False, sort_keys=True, separators=(",", ":"))
    return hashlib.sha256(serialized.encode("utf-8")).hexdigest()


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
                raise ValueError(f"Il record alla riga {line_number} non è un oggetto JSON")
            rows.append(row)
    return rows


def write_jsonl(path: Path, rows: Iterable[dict[str, Any]], force: bool = False) -> None:
    if path.exists() and not force:
        raise FileExistsError(f"{path} esiste già; usa --force per sostituirlo")
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="\n") as handle:
        for row in rows:
            handle.write(json.dumps(row, ensure_ascii=False, separators=(",", ":")) + "\n")


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def validate_questions(rows: list[dict[str, Any]]) -> list[str]:
    errors: list[str] = []
    seen: set[str] = set()
    for row in rows:
        rid = record_id(row)
        if rid in seen:
            errors.append(f"ID duplicato: {rid}")
        seen.add(rid)
        try:
            question_text(row)
            task_type(row)
        except ValueError as exc:
            errors.append(str(exc))
    return errors


def describe(rows: list[dict[str, Any]]) -> dict[str, Any]:
    by_dataset = collections.Counter(dataset_name(row) for row in rows)
    by_language = collections.Counter((dataset_name(row), language(row)) for row in rows)
    by_task = collections.Counter(task_type(row) for row in rows)
    mmlu = collections.Counter(mmlu_subject(row) for row in rows if dataset_name(row) == "mmlu")
    return {
        "records": len(rows),
        "datasets": dict(sorted(by_dataset.items())),
        "dataset_language": {f"{d}/{lang}": n for (d, lang), n in sorted(by_language.items())},
        "task_types": dict(sorted(by_task.items())),
        "mmlu_subjects": dict(sorted(mmlu.items())),
        "first_record_keys": sorted(rows[0].keys()) if rows else [],
    }


def choose(rng: random.Random, candidates: list[dict[str, Any]], n: int, label: str) -> list[dict[str, Any]]:
    if len(candidates) < n:
        raise ValueError(f"Campione {label}: richiesti {n} record, disponibili {len(candidates)}")
    ordered = sorted(candidates, key=record_id)
    return rng.sample(ordered, n)


def rapid_sample(rows: list[dict[str, Any]], seed: int) -> list[dict[str, Any]]:
    rng = random.Random(seed)
    selected: list[dict[str, Any]] = []
    simple_targets = {"medqa": 50, "medmcqa": 50, "pubmedqa": 50, "medcalc_bench": 50}
    for name, count in simple_targets.items():
        candidates = [row for row in rows if dataset_name(row) == name]
        selected.extend(choose(rng, candidates, count, name))

    for lang in ("en", "it"):
        candidates = [
            row for row in rows if dataset_name(row) == "medexpqa" and language(row) == lang
        ]
        selected.extend(choose(rng, candidates, 20, f"medexpqa/{lang}"))

    for subject in RAPID_PRESET["mmlu"]:
        candidates = [
            row
            for row in rows
            if dataset_name(row) == "mmlu" and mmlu_subject(row) == subject
        ]
        selected.extend(choose(rng, candidates, 10, f"mmlu/{subject}"))

    if len({record_id(row) for row in selected}) != len(selected):
        raise ValueError("Il campione contiene ID duplicati")

    result = []
    for index, row in enumerate(selected, 1):
        copy = dict(row)
        copy["_sample"] = {"preset": "glimmer_medical_rapid_v1", "seed": seed, "order": index}
        result.append(copy)
    return result


def request_json(
    method: str,
    url: str,
    payload: dict[str, Any] | None,
    api_key: str,
    timeout: float,
) -> dict[str, Any]:
    data = None if payload is None else json.dumps(payload).encode("utf-8")
    headers = {"Accept": "application/json"}
    if data is not None:
        headers["Content-Type"] = "application/json"
    if api_key:
        headers["Authorization"] = f"Bearer {api_key}"
    request = urllib.request.Request(url, data=data, headers=headers, method=method)
    try:
        with urllib.request.urlopen(request, timeout=timeout) as response:
            body = response.read().decode("utf-8")
            return json.loads(body)
    except urllib.error.HTTPError as exc:
        body = exc.read().decode("utf-8", errors="replace")
        raise RuntimeError(f"HTTP {exc.code} da {url}: {body[:1000]}") from exc
    except urllib.error.URLError as exc:
        raise RuntimeError(f"Endpoint non raggiungibile {url}: {exc.reason}") from exc


def discover_model(api_base: str, api_key: str, timeout: float) -> str:
    response = request_json("GET", api_base.rstrip("/") + "/models", None, api_key, timeout)
    models = response.get("data", [])
    ids = [str(item.get("id")) for item in models if isinstance(item, dict) and item.get("id")]
    if len(ids) == 1:
        return ids[0]
    if not ids:
        raise RuntimeError("Nessun modello caricato secondo /v1/models")
    raise RuntimeError("Più modelli caricati; specifica --model. Disponibili: " + ", ".join(ids))


def response_text(response: dict[str, Any]) -> str:
    try:
        content = response["choices"][0]["message"]["content"]
    except (KeyError, IndexError, TypeError) as exc:
        raise RuntimeError("Risposta API priva di choices[0].message.content") from exc
    if isinstance(content, str):
        return content
    return stringify(content)


def reasoning_text(response: dict[str, Any]) -> str | None:
    try:
        message = response["choices"][0]["message"]
    except (KeyError, IndexError, TypeError):
        return None
    for key in ("reasoning_content", "reasoning"):
        value = message.get(key) if isinstance(message, dict) else None
        if value not in (None, ""):
            return stringify(value)
    return None


def parse_json_answer(text: str) -> tuple[str | None, str]:
    decoder = json.JSONDecoder()
    answers: list[Any] = []
    for index, character in enumerate(text):
        if character != "{":
            continue
        try:
            value, _ = decoder.raw_decode(text[index:])
        except json.JSONDecodeError:
            continue
        if isinstance(value, dict) and "answer" in value:
            answers.append(value["answer"])
    if not answers:
        return None, "invalid"
    answer = answers[-1]
    if answer is None or isinstance(answer, (dict, list)):
        return None, "invalid"
    return stringify(answer).strip(), "valid"


def existing_ids(path: Path) -> set[str]:
    if not path.exists():
        return set()
    result: set[str] = set()
    for row in read_jsonl(path):
        if row.get("status") == "ok" and row.get("question_id") is not None:
            result.add(str(row["question_id"]))
    return result


def run_batch(args: argparse.Namespace) -> None:
    input_path = Path(args.input)
    output_path = Path(args.output)
    rows = read_jsonl(input_path)
    errors = validate_questions(rows)
    if errors:
        raise ValueError("Schema non valido:\n- " + "\n- ".join(errors[:20]))

    api_base = args.api_base.rstrip("/")
    model = args.model
    if model == "auto":
        model = discover_model(api_base, args.api_key, args.timeout)

    completed = existing_ids(output_path)
    remaining = [row for row in rows if record_id(row) not in completed]
    if args.limit is not None:
        remaining = remaining[: args.limit]

    output_path.parent.mkdir(parents=True, exist_ok=True)
    meta_path = output_path.with_suffix(output_path.suffix + ".meta.json")
    metadata = {
        "runner_version": RUNNER_VERSION,
        "created_at_utc": utc_now(),
        "input_path": str(input_path),
        "input_sha256": sha256_file(input_path),
        "input_records": len(rows),
        "api_base": api_base,
        "model": model,
        "temperature": args.temperature,
        "top_p": args.top_p,
        "seed": None if args.no_seed else args.seed,
        "max_tokens": args.max_tokens,
        "reasoning_strength": args.reasoning_strength,
        "prompt_protocol": PROMPT_PROTOCOL_VERSION,
        "prompt_sha256": prompt_protocol_sha256(args.reasoning_strength),
        "timeout_seconds": args.timeout,
        "note": "Inference only: answer_key.jsonl and records.jsonl were not read.",
    }
    if meta_path.exists():
        prior = json.loads(meta_path.read_text(encoding="utf-8"))
        for key in (
            "input_sha256",
            "api_base",
            "model",
            "temperature",
            "top_p",
            "seed",
            "max_tokens",
            "reasoning_strength",
            "prompt_sha256",
        ):
            if prior.get(key) != metadata.get(key):
                raise RuntimeError(
                    f"Ripresa non sicura: {key} differisce ({prior.get(key)!r} != {metadata.get(key)!r}). "
                    "Usa un nuovo --output."
                )
    else:
        meta_path.write_text(json.dumps(metadata, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")

    print(f"Modello: {model}")
    print(f"Input: {len(rows)} | già completate: {len(completed)} | da eseguire: {len(remaining)}")
    if not remaining:
        print("Nessuna domanda da eseguire.")
        return

    with output_path.open("a", encoding="utf-8", newline="\n") as handle:
        for position, row in enumerate(remaining, 1):
            rid = record_id(row)
            system, user = build_prompt(row, args.reasoning_strength)
            payload: dict[str, Any] = {
                "model": model,
                "messages": [
                    {"role": "system", "content": system},
                    {"role": "user", "content": user},
                ],
                "temperature": args.temperature,
                "top_p": args.top_p,
                "max_tokens": args.max_tokens,
                "stream": False,
            }
            if not args.no_seed:
                payload["seed"] = args.seed

            started = time.perf_counter()
            api_response: dict[str, Any] | None = None
            error_message: str | None = None
            for attempt in range(args.retries + 1):
                try:
                    api_response = request_json(
                        "POST",
                        api_base + "/chat/completions",
                        payload,
                        args.api_key,
                        args.timeout,
                    )
                    break
                except RuntimeError as exc:
                    error_message = str(exc)
                    if attempt < args.retries:
                        time.sleep(min(2**attempt, 4))

            elapsed = time.perf_counter() - started
            result: dict[str, Any] = {
                "question_id": rid,
                "dataset": dataset_name(row),
                "language": language(row),
                "task_type": task_type(row),
                "model": model,
                "timestamp_utc": utc_now(),
                "latency_seconds": round(elapsed, 6),
            }
            if api_response is not None:
                raw_response = response_text(api_response)
                parsed_answer, parse_status = parse_json_answer(raw_response)
                result.update(
                    {
                        "status": "ok",
                        "raw_response": raw_response,
                        "reasoning_content": reasoning_text(api_response),
                        "parsed_answer": parsed_answer,
                        "parse_status": parse_status,
                        "finish_reason": api_response.get("choices", [{}])[0].get("finish_reason"),
                        "usage": api_response.get("usage"),
                    }
                )
            else:
                result.update({"status": "error", "error": error_message})

            handle.write(json.dumps(result, ensure_ascii=False, separators=(",", ":")) + "\n")
            handle.flush()
            status = result["status"].upper()
            print(f"[{position:03d}/{len(remaining):03d}] {status} {dataset_name(row)}/{rid} {elapsed:.2f}s")


def inspect_command(args: argparse.Namespace) -> None:
    path = Path(args.input)
    rows = read_jsonl(path)
    report = describe(rows)
    report["sha256"] = sha256_file(path)
    report["validation_errors"] = validate_questions(rows)[:50]
    print(json.dumps(report, ensure_ascii=False, indent=2))
    if report["validation_errors"]:
        raise SystemExit(2)


def sample_command(args: argparse.Namespace) -> None:
    input_path = Path(args.input)
    rows = read_jsonl(input_path)
    errors = validate_questions(rows)
    if errors:
        raise ValueError("Schema non valido:\n- " + "\n- ".join(errors[:20]))
    sample = rapid_sample(rows, args.seed)
    write_jsonl(Path(args.output), sample, force=args.force)
    print(json.dumps(describe(sample), ensure_ascii=False, indent=2))
    print(f"Campione scritto in {args.output}")


def parser() -> argparse.ArgumentParser:
    root = argparse.ArgumentParser(
        description="Campiona e interroga benchmark medici con LM Studio/Ollama.",
    )
    commands = root.add_subparsers(dest="command", required=True)

    inspect_parser = commands.add_parser("inspect", help="Controlla schema e conteggi senza inviare richieste")
    inspect_parser.add_argument("--input", default="data/processed/questions.jsonl")
    inspect_parser.set_defaults(func=inspect_command)

    sample_parser = commands.add_parser("sample", help="Crea glimmer_medical_rapid_v1 (300 domande)")
    sample_parser.add_argument("--input", default="data/processed/questions.jsonl")
    sample_parser.add_argument("--output", default="data/batches/glimmer_medical_rapid_v1.jsonl")
    sample_parser.add_argument("--seed", type=int, default=20260813)
    sample_parser.add_argument("--force", action="store_true")
    sample_parser.set_defaults(func=sample_command)

    run_parser = commands.add_parser("run", help="Esegue un JSONL contro un endpoint OpenAI-compatible")
    run_parser.add_argument("--input", required=True)
    run_parser.add_argument("--output", required=True)
    run_parser.add_argument("--api-base", default="http://127.0.0.1:1234/v1")
    run_parser.add_argument("--api-key", default="lm-studio")
    run_parser.add_argument("--model", default="auto", help="ID modello; auto funziona se /models ne espone uno solo")
    run_parser.add_argument("--temperature", type=float, default=0.0)
    run_parser.add_argument("--top-p", type=float, default=1.0)
    run_parser.add_argument("--seed", type=int, default=42)
    run_parser.add_argument("--no-seed", action="store_true", help="Per server che non accettano il parametro seed")
    run_parser.add_argument("--max-tokens", type=int, default=512)
    run_parser.add_argument(
        "--reasoning-strength",
        choices=("low", "medium", "high", "xhigh"),
        default="low",
        help="Livello Muse Glimmer inserito esplicitamente nel system prompt",
    )
    run_parser.add_argument("--timeout", type=float, default=180.0)
    run_parser.add_argument("--retries", type=int, default=2)
    run_parser.add_argument("--limit", type=int, help="Solo le prime N non ancora completate (utile per smoke test)")
    run_parser.set_defaults(func=run_batch)
    return root


def main() -> int:
    args = parser().parse_args()
    try:
        args.func(args)
        return 0
    except (FileNotFoundError, FileExistsError, ValueError, RuntimeError) as exc:
        print(f"ERRORE: {exc}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
