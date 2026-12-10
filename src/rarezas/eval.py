"""Offline evaluation of the natural-language query corpus."""

from __future__ import annotations

from pathlib import Path
from time import perf_counter

import yaml

from .config import RunPaths, load_vocab
from .llm.base import FilterError, ProviderError
from .llm.execute import execute
from .llm.prompts import QUERY_SYSTEM
from .llm.registry import record_call
from .llm.schema import FILTER_SCHEMA, parse_filter
from .zoobot import load_embeddings, read_classified_objects

QUERIES_PATH = Path(__file__).resolve().parents[2] / "config" / "queries.yaml"


def _substitute(value, top_oid: int | None):
    if isinstance(value, dict):
        return {key: _substitute(item, top_oid) for key, item in value.items()}
    if isinstance(value, list):
        return [_substitute(item, top_oid) for item in value]
    if isinstance(value, str) and "{{top_oid}}" in value:
        if top_oid is None:
            raise ValueError("el corpus usa {{top_oid}} y no se indicó ningún oid")
        if value.strip() == "{{top_oid}}":
            return int(top_oid)
        return value.replace("{{top_oid}}", str(int(top_oid)))
    return value


def load_queries(path: Path, top_oid: int | None = None) -> list[dict]:
    """Load the corpus, replacing the ``{{top_oid}}`` placeholder."""
    data = yaml.safe_load(Path(path).read_text()) or []
    if not isinstance(data, list):
        raise ValueError("el corpus de consultas debe ser una lista")
    return [
        {
            "text": str(_substitute(item["text"], top_oid)),
            "expected": _substitute(item.get("expected", {}), top_oid),
            "kind": str(item["kind"]),
        }
        for item in data
    ]


def canonical(filt: dict, vocab: dict | None = None) -> dict:
    """Normalise a filter for comparison (design §7.5)."""
    if "clarify" in filt:
        return {"clarify": True} if filt.get("clarify") else {}
    return parse_filter(dict(filt), vocab if vocab is not None else load_vocab())


def _same(expected, got) -> bool:
    if isinstance(expected, (int, float)) and not isinstance(expected, bool):
        if not isinstance(got, (int, float)) or isinstance(got, bool):
            return False
        return abs(float(expected) - float(got)) <= 1e-6
    return expected == got


def matches(expected: dict, got: dict) -> bool:
    """True when both filters are canonically identical."""
    left = canonical(expected)
    right = canonical(got)
    if set(left) != set(right):
        return False
    return all(_same(left[key], right[key]) for key in left)


def planned_calls(queries: list[dict]) -> int:
    """Upper bound of model calls: one retry per query."""
    return 2 * len(queries)


def _top_oid(objects) -> int:
    return int(objects.loc[objects["score"].idxmax(), "oid"])


def eval_queries(
    run: RunPaths,
    provider,
    cfg: dict,
    results_dir: Path,
    queries: list[dict] | None = None,
    vocab: dict | None = None,
) -> dict:
    """Run every query once, score it against the corpus and log a JSONL row."""
    objects = read_classified_objects(run)
    embeddings = load_embeddings(run, objects)
    vocabulary = vocab if vocab is not None else load_vocab()
    if queries is None:
        queries = load_queries(QUERIES_PATH, top_oid=_top_oid(objects))

    saved = yaml.safe_load(run.config.read_text()) or {}
    image = saved.get("image", {})
    exec_cfg = dict(cfg)
    exec_cfg["image"] = {
        "width": image.get("width"),
        "height": image.get("height"),
    }

    rows: list[dict] = []
    for query in queries:
        start = perf_counter()
        got: dict = {}
        error = None
        try:
            raw = provider.generate_structured(
                QUERY_SYSTEM, query["text"], FILTER_SCHEMA
            )
            got = canonical(raw, vocabulary)
            if "clarify" not in got:
                execute(got, objects, embeddings, exec_cfg)
            ok = matches(query["expected"], got)
        except (FilterError, ProviderError) as exc:
            ok = False
            error = str(exc)

        row = {
            "query": query["text"],
            "expected": query["expected"],
            "got": got,
            "ok": ok,
            "latency_s": perf_counter() - start,
            "provider": provider.name,
            "model": provider.model,
        }
        rows.append(row)
        record_call(results_dir, kind="eval", error=error, **row)

    return {
        "total": len(rows),
        "correct": sum(1 for row in rows if row["ok"]),
        "rows": rows,
    }
