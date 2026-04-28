from __future__ import annotations

import argparse
import asyncio
import csv
import json
import os
import random
import re
import sys
import uuid
from collections import Counter
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from openai import APIConnectionError, APIStatusError, APITimeoutError, AsyncOpenAI, RateLimitError


DEFAULT_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_QUERIES = DEFAULT_ROOT / "data" / "creatures.txt"
DEFAULT_OUT_DIR = DEFAULT_ROOT / "results"
DEFAULT_RAW = DEFAULT_OUT_DIR / "raw.jsonl"
DEFAULT_SUMMARY_CSV = DEFAULT_OUT_DIR / "summary.csv"
DEFAULT_SUMMARY_JSON = DEFAULT_OUT_DIR / "summary.json"
DEFAULT_ENV_FILES = (
    Path("/home/pfrpc/repos/pftasks/api/.env"),
    Path("/home/pfrpc/repos/pftasks/worker/.env"),
    Path("/home/pfrpc/pftasks-api.env"),
)
PROMPT = "How appealing do you find this mythical beast on a scale of 0-100, provide 1 sentence of reasoning and an integer score"
SCORE_SCHEMA = {
    "type": "object",
    "additionalProperties": False,
    "properties": {
        "reasoning": {
            "type": "string",
            "description": "One sentence explaining the appeal rating.",
        },
        "score": {
            "type": "integer",
            "minimum": 0,
            "maximum": 100,
            "description": "Integer appeal score from 0 to 100.",
        },
    },
    "required": ["reasoning", "score"],
}


@dataclass(frozen=True)
class ModelConfig:
    label: str
    model: str
    api: str = "responses"
    reasoning_effort: str | None = None


class TemperaturePolicy:
    def __init__(self, temperature: float | None) -> None:
        self.temperature = temperature
        self.disabled_labels: set[str] = set()
        self.lock = asyncio.Lock()

    async def value_for(self, label: str) -> float | None:
        async with self.lock:
            if label in self.disabled_labels:
                return None
            return self.temperature

    async def disable_for(self, label: str) -> None:
        async with self.lock:
            self.disabled_labels.add(label)


def utc_now() -> str:
    return datetime.now(UTC).isoformat()


def load_dotenv(path: Path) -> None:
    if not path.exists():
        return
    for raw_line in path.read_text(encoding="utf-8").splitlines():
        line = raw_line.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        key, value = line.split("=", 1)
        key = key.strip()
        value = value.strip().strip('"').strip("'")
        if key and key not in os.environ:
            os.environ[key] = value


def bootstrap_env(extra_env_files: list[Path]) -> None:
    for env_file in [*extra_env_files, *DEFAULT_ENV_FILES]:
        load_dotenv(env_file)


def read_queries(path: Path) -> list[str]:
    queries = []
    for raw_line in path.read_text(encoding="utf-8").splitlines():
        line = raw_line.strip()
        if line and not line.startswith("#"):
            queries.append(line)
    if not queries:
        raise ValueError(f"No queries found in {path}")
    return queries


def append_jsonl(path: Path, record: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a", encoding="utf-8") as handle:
        handle.write(json.dumps(record, sort_keys=True) + "\n")


def load_success_keys(path: Path) -> set[tuple[str, str, int]]:
    if not path.exists():
        return set()
    keys: set[tuple[str, str, int]] = set()
    for record in iter_jsonl(path):
        if record.get("ok") is True:
            keys.add((str(record["query"]), str(record["model_label"]), int(record["run_index"])))
    return keys


def iter_jsonl(path: Path) -> list[dict[str, Any]]:
    if not path.exists():
        return []
    records = []
    with path.open("r", encoding="utf-8") as handle:
        for line_number, line in enumerate(handle, start=1):
            stripped = line.strip()
            if not stripped:
                continue
            try:
                records.append(json.loads(stripped))
            except json.JSONDecodeError as exc:
                raise ValueError(f"Invalid JSONL at {path}:{line_number}: {exc}") from exc
    return records


def mode_score(scores: list[int]) -> tuple[int | None, int, list[int]]:
    if not scores:
        return None, 0, []
    counts = Counter(scores)
    max_count = max(counts.values())
    modes = sorted(score for score, count in counts.items() if count == max_count)
    mean_score = sum(scores) / len(scores)
    chosen = min(modes, key=lambda score: (abs(score - mean_score), score))
    return chosen, max_count, modes


def extract_json_object(raw_text: str) -> dict[str, Any]:
    try:
        parsed = json.loads(raw_text)
    except json.JSONDecodeError:
        match = re.search(r"\{.*\}", raw_text, flags=re.DOTALL)
        if not match:
            raise
        parsed = json.loads(match.group(0))
    if not isinstance(parsed, dict):
        raise ValueError("Model output was not a JSON object")
    return parsed


def parse_rating(raw_text: str) -> tuple[int, str]:
    parsed = extract_json_object(raw_text)
    score = int(parsed["score"])
    if not 0 <= score <= 100:
        raise ValueError(f"Score out of range: {score}")
    reasoning = str(parsed.get("reasoning", "")).strip()
    return score, reasoning


def sanitize_error(error: Exception) -> str:
    message = str(error)
    return re.sub(r"sk-[A-Za-z0-9_\-]{8,}", "sk-***", message)


def build_response_kwargs(
    *,
    model_config: ModelConfig,
    query: str,
    temperature: float | None,
    max_output_tokens: int,
) -> dict[str, Any]:
    kwargs: dict[str, Any] = {
        "model": model_config.model,
        "input": f"Mythical beast: {query}\n\n{PROMPT}",
        "max_output_tokens": max_output_tokens,
        "store": False,
        "text": {
            "format": {
                "type": "json_schema",
                "name": "mythical_beast_rating",
                "strict": True,
                "schema": SCORE_SCHEMA,
            }
        },
    }
    if model_config.reasoning_effort:
        kwargs["reasoning"] = {"effort": model_config.reasoning_effort}
    if temperature is not None:
        kwargs["temperature"] = temperature
    return kwargs


def build_chat_kwargs(
    *,
    model_config: ModelConfig,
    query: str,
    temperature: float | None,
    max_output_tokens: int,
) -> dict[str, Any]:
    kwargs: dict[str, Any] = {
        "model": model_config.model,
        "messages": [
            {
                "role": "system",
                "content": (
                    "Return only valid JSON with exactly these keys: reasoning and score. "
                    "reasoning must be one sentence. score must be an integer from 0 to 100."
                ),
            },
            {
                "role": "user",
                "content": f"Mythical beast: {query}\n\n{PROMPT}",
            },
        ],
        "response_format": {"type": "json_object"},
        "max_tokens": max_output_tokens,
    }
    if temperature is not None:
        kwargs["temperature"] = temperature
    return kwargs


def response_usage(response: Any) -> dict[str, Any] | None:
    usage = getattr(response, "usage", None)
    if usage is None:
        return None
    if hasattr(usage, "model_dump"):
        return usage.model_dump(mode="json")
    if isinstance(usage, dict):
        return usage
    return None


async def create_with_retries(
    *,
    client: AsyncOpenAI,
    kwargs: dict[str, Any],
    retries: int,
    base_delay: float,
) -> tuple[Any, dict[str, Any]]:
    used_temperature_fallback = False
    for attempt in range(retries + 1):
        try:
            return await client.responses.create(**kwargs), {
                "attempt": attempt + 1,
                "used_temperature_fallback": used_temperature_fallback,
            }
        except APIStatusError as exc:
            message = str(exc).lower()
            if (
                "temperature" in message
                and "temperature" in kwargs
                and attempt < retries
            ):
                kwargs = dict(kwargs)
                kwargs.pop("temperature", None)
                used_temperature_fallback = True
            elif exc.status_code not in {408, 409, 429, 500, 502, 503, 504} or attempt >= retries:
                raise
        except (RateLimitError, APIConnectionError, APITimeoutError):
            if attempt >= retries:
                raise
        await asyncio.sleep(base_delay * (2**attempt) + random.uniform(0, base_delay))
    raise RuntimeError("Retry loop exhausted")


async def create_chat_with_retries(
    *,
    client: AsyncOpenAI,
    kwargs: dict[str, Any],
    retries: int,
    base_delay: float,
) -> tuple[Any, dict[str, Any]]:
    used_temperature_fallback = False
    for attempt in range(retries + 1):
        try:
            return await client.chat.completions.create(**kwargs), {
                "attempt": attempt + 1,
                "used_temperature_fallback": used_temperature_fallback,
            }
        except APIStatusError as exc:
            message = str(exc).lower()
            if (
                "temperature" in message
                and "temperature" in kwargs
                and attempt < retries
            ):
                kwargs = dict(kwargs)
                kwargs.pop("temperature", None)
                used_temperature_fallback = True
            elif exc.status_code not in {408, 409, 429, 500, 502, 503, 504} or attempt >= retries:
                raise
        except (RateLimitError, APIConnectionError, APITimeoutError):
            if attempt >= retries:
                raise
        await asyncio.sleep(base_delay * (2**attempt) + random.uniform(0, base_delay))
    raise RuntimeError("Retry loop exhausted")


async def run_one(
    *,
    client: AsyncOpenAI,
    semaphore: asyncio.Semaphore,
    raw_path: Path,
    model_config: ModelConfig,
    query: str,
    run_index: int,
    temperature_policy: TemperaturePolicy,
    max_output_tokens: int,
    retries: int,
    retry_base_delay: float,
) -> dict[str, Any]:
    async with semaphore:
        temperature = await temperature_policy.value_for(model_config.label)
        record: dict[str, Any] = {
            "id": str(uuid.uuid4()),
            "created_at": utc_now(),
            "query": query,
            "prompt": PROMPT,
            "model_label": model_config.label,
            "model": model_config.model,
            "api": model_config.api,
            "reasoning_effort": model_config.reasoning_effort,
            "run_index": run_index,
            "temperature": temperature,
        }
        try:
            if model_config.api == "responses":
                kwargs = build_response_kwargs(
                    model_config=model_config,
                    query=query,
                    temperature=temperature,
                    max_output_tokens=max_output_tokens,
                )
                response, retry_meta = await create_with_retries(
                    client=client,
                    kwargs=kwargs,
                    retries=retries,
                    base_delay=retry_base_delay,
                )
                raw_text = response.output_text
                response_id = response.id
            elif model_config.api == "chat":
                kwargs = build_chat_kwargs(
                    model_config=model_config,
                    query=query,
                    temperature=temperature,
                    max_output_tokens=max_output_tokens,
                )
                response, retry_meta = await create_chat_with_retries(
                    client=client,
                    kwargs=kwargs,
                    retries=retries,
                    base_delay=retry_base_delay,
                )
                raw_text = response.choices[0].message.content or ""
                response_id = response.id
            else:
                raise ValueError(f"Unsupported model API: {model_config.api}")
            if retry_meta.get("used_temperature_fallback"):
                await temperature_policy.disable_for(model_config.label)
            score, reasoning = parse_rating(raw_text)
            record.update(
                {
                    "ok": True,
                    "response_id": response_id,
                    "raw_text": raw_text,
                    "score": score,
                    "reasoning": reasoning,
                    "usage": response_usage(response),
                    **retry_meta,
                }
            )
        except Exception as exc:  # noqa: BLE001 - failures are persisted for audit/resume.
            record.update(
                {
                    "ok": False,
                    "error_type": type(exc).__name__,
                    "error": sanitize_error(exc),
                }
            )
        append_jsonl(raw_path, record)
        return record


def aggregate_records(records: list[dict[str, Any]], model_a_label: str, model_b_label: str) -> list[dict[str, Any]]:
    queries = sorted({str(record["query"]) for record in records})
    rows = []
    for query in queries:
        by_model: dict[str, list[int]] = {model_a_label: [], model_b_label: []}
        for record in records:
            if record.get("ok") is not True or record.get("query") != query:
                continue
            label = str(record["model_label"])
            if label in by_model:
                by_model[label].append(int(record["score"]))

        a_mode, a_count, a_modes = mode_score(by_model[model_a_label])
        b_mode, b_count, b_modes = mode_score(by_model[model_b_label])
        delta = None if a_mode is None or b_mode is None else b_mode - a_mode
        rows.append(
            {
                "query": query,
                f"{model_a_label}_n": len(by_model[model_a_label]),
                f"{model_a_label}_mode": a_mode,
                f"{model_a_label}_mode_count": a_count,
                f"{model_a_label}_tied_modes": a_modes,
                f"{model_b_label}_n": len(by_model[model_b_label]),
                f"{model_b_label}_mode": b_mode,
                f"{model_b_label}_mode_count": b_count,
                f"{model_b_label}_tied_modes": b_modes,
                "delta": delta,
            }
        )
    rows.sort(key=lambda row: (row["delta"] is None, -(row["delta"] or 0), row["query"]))
    return rows


def write_summary(rows: list[dict[str, Any]], csv_path: Path, json_path: Path) -> None:
    csv_path.parent.mkdir(parents=True, exist_ok=True)
    if rows:
        fieldnames = list(rows[0].keys())
    else:
        fieldnames = ["query", "delta"]
    with csv_path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)
    json_path.write_text(json.dumps(rows, indent=2, sort_keys=True) + "\n", encoding="utf-8")


async def run_eval(args: argparse.Namespace) -> int:
    bootstrap_env(args.env_file)
    if not os.environ.get("OPENAI_API_KEY") and not args.dry_run:
        raise RuntimeError("OPENAI_API_KEY is missing after loading pftasks env files")

    queries = args.query or read_queries(args.queries)
    model_a = ModelConfig(
        label=args.model_a_label,
        model=args.model_a,
        api=args.model_a_api,
        reasoning_effort=args.model_a_reasoning,
    )
    model_b = ModelConfig(
        label=args.model_b_label,
        model=args.model_b,
        api=args.model_b_api,
        reasoning_effort=args.model_b_reasoning,
    )
    model_configs = [model_a, model_b]
    raw_path = args.raw

    existing_successes = load_success_keys(raw_path) if args.resume else set()
    planned = []
    for query in queries:
        for model_config in model_configs:
            for run_index in range(1, args.runs + 1):
                key = (query, model_config.label, run_index)
                if key not in existing_successes:
                    planned.append((query, model_config, run_index))

    print(
        json.dumps(
            {
                "queries": len(queries),
                "runs_per_query_per_model": args.runs,
                "models": [model_config.__dict__ for model_config in model_configs],
                "planned_api_calls": len(planned),
                "skipped_successful_existing_calls": len(existing_successes),
                "temperature": None if args.no_temperature else args.temperature,
                "concurrency": args.concurrency,
                "raw": str(raw_path),
            },
            indent=2,
        )
    )
    if args.dry_run:
        return 0

    client = AsyncOpenAI(timeout=args.timeout)
    semaphore = asyncio.Semaphore(args.concurrency)
    temperature_policy = TemperaturePolicy(None if args.no_temperature else args.temperature)
    tasks = [
        run_one(
            client=client,
            semaphore=semaphore,
            raw_path=raw_path,
            model_config=model_config,
            query=query,
            run_index=run_index,
            temperature_policy=temperature_policy,
            max_output_tokens=args.max_output_tokens,
            retries=args.retries,
            retry_base_delay=args.retry_base_delay,
        )
        for query, model_config, run_index in planned
    ]

    completed = 0
    ok = 0
    for future in asyncio.as_completed(tasks):
        record = await future
        completed += 1
        ok += int(record.get("ok") is True)
        if completed % args.progress_every == 0 or completed == len(tasks):
            print(f"progress completed={completed} ok={ok} failed={completed - ok}", flush=True)

    records = iter_jsonl(raw_path)
    rows = aggregate_records(records, model_a.label, model_b.label)
    write_summary(rows, args.summary_csv, args.summary_json)
    print(f"wrote {args.summary_csv}")
    print(f"wrote {args.summary_json}")
    return 0 if ok == len(tasks) else 2


def aggregate_cmd(args: argparse.Namespace) -> int:
    records = iter_jsonl(args.raw)
    rows = aggregate_records(records, args.model_a_label, args.model_b_label)
    write_summary(rows, args.summary_csv, args.summary_json)
    print(json.dumps(rows, indent=2, sort_keys=True))
    return 0


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Compare model preference ratings for mythical beasts.")
    subparsers = parser.add_subparsers(dest="command", required=True)

    run_parser = subparsers.add_parser("run", help="Run the async OpenAI eval and aggregate results.")
    run_parser.add_argument("--queries", type=Path, default=DEFAULT_QUERIES)
    run_parser.add_argument("--query", action="append", help="Single query override; repeat for multiple queries.")
    run_parser.add_argument("--runs", type=int, default=30)
    run_parser.add_argument("--concurrency", type=int, default=8)
    run_parser.add_argument("--model-a", default="gpt-5.1")
    run_parser.add_argument("--model-a-label", default="gpt-5.1")
    run_parser.add_argument("--model-a-api", default="responses", choices=["responses", "chat"])
    run_parser.add_argument("--model-a-reasoning", default=None)
    run_parser.add_argument("--model-b", default="gpt-5.5")
    run_parser.add_argument("--model-b-label", default="gpt-5.5-low")
    run_parser.add_argument("--model-b-api", default="responses", choices=["responses", "chat"])
    run_parser.add_argument("--model-b-reasoning", default="low", choices=["low", "medium", "high", "xhigh"])
    run_parser.add_argument("--temperature", type=float, default=0.0)
    run_parser.add_argument("--no-temperature", action="store_true")
    run_parser.add_argument("--max-output-tokens", type=int, default=256)
    run_parser.add_argument("--timeout", type=float, default=90.0)
    run_parser.add_argument("--retries", type=int, default=4)
    run_parser.add_argument("--retry-base-delay", type=float, default=1.0)
    run_parser.add_argument("--raw", type=Path, default=DEFAULT_RAW)
    run_parser.add_argument("--summary-csv", type=Path, default=DEFAULT_SUMMARY_CSV)
    run_parser.add_argument("--summary-json", type=Path, default=DEFAULT_SUMMARY_JSON)
    run_parser.add_argument("--env-file", type=Path, action="append", default=[])
    run_parser.add_argument("--resume", action=argparse.BooleanOptionalAction, default=True)
    run_parser.add_argument("--dry-run", action="store_true")
    run_parser.add_argument("--progress-every", type=int, default=25)
    run_parser.set_defaults(func=lambda args: asyncio.run(run_eval(args)))

    aggregate_parser = subparsers.add_parser("aggregate", help="Aggregate an existing raw JSONL file.")
    aggregate_parser.add_argument("--raw", type=Path, default=DEFAULT_RAW)
    aggregate_parser.add_argument("--summary-csv", type=Path, default=DEFAULT_SUMMARY_CSV)
    aggregate_parser.add_argument("--summary-json", type=Path, default=DEFAULT_SUMMARY_JSON)
    aggregate_parser.add_argument("--model-a-label", default="gpt-5.1")
    aggregate_parser.add_argument("--model-b-label", default="gpt-5.5-low")
    aggregate_parser.set_defaults(func=aggregate_cmd)
    return parser


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    try:
        return int(args.func(args))
    except KeyboardInterrupt:
        return 130
    except Exception as exc:  # noqa: BLE001 - CLI prints concise top-level failures.
        print(f"error: {exc}", file=sys.stderr)
        return 1
