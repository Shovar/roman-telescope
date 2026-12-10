"""Natural-language query: model output, validated filter, rows, rule fallback."""

from __future__ import annotations

import time
import re
from dataclasses import dataclass
from pathlib import Path

import pandas as pd

from .base import FilterError, LLMProvider, ProviderError, QueryError
from .execute import execute
from .prompts import QUERY_SYSTEM
from .registry import record_call
from .rules import feature_order_conflict, rule_filter, unsupported_features
from .schema import FILTER_SCHEMA, describe, parse_filter


@dataclass
class QueryResult:
    interpreted: str
    filt: dict
    rows: pd.DataFrame
    attempts: int
    clarify: str | None
    source: str = "llm"


def _retry_user(text: str, error: str) -> str:
    return (
        f"{text}\n\n"
        f"Tu respuesta falló la validación: {error}. "
        "Devuelve solo el JSON corregido."
    )


def _log(
    results_dir: Path,
    provider: LLMProvider | None,
    started: float,
    *,
    ok: bool,
    error: str | None = None,
    kind: str = "query",
) -> None:
    record_call(
        results_dir,
        provider=provider.name if provider else "rules",
        model=provider.model if provider else "rules",
        kind=kind,
        latency_s=time.perf_counter() - started,
        ok=ok,
        error=error,
    )


def answer(
    text: str,
    provider: LLMProvider,
    objects: pd.DataFrame,
    embeddings,
    vocab: dict,
    cfg: dict,
    results_dir: Path,
) -> QueryResult:
    """Turn ``text`` into a validated filter and execute it, retrying once.

    A ``clarify`` answer is only accepted when the rule parser cannot derive a
    filter either; otherwise the model is told to translate it.  If both
    attempts fail, the deterministic parser is the last resort, so a small or
    unreachable model degrades to rules instead of an error.
    """
    if re.search(r"\b(?:rar(?:[oa]s?|eza)|an[oó]mal\w*)\b", text, re.IGNORECASE):
        question = "La rareza ya no se calcula. Indica una característica morfológica."
        return QueryResult("", {"clarify": question}, objects.iloc[0:0].copy(), 0, question, source="reglas")
    if unsupported_features(text):
        question = "No se admiten anillos ni varias características Zoobot simultáneas; elige una."
        return QueryResult("", {"clarify": question}, objects.iloc[0:0].copy(), 0, question, source="reglas")
    if feature_order_conflict(text):
        question = "Al elegir una característica Zoobot se ordena por su probabilidad, no por brillo o tamaño."
        return QueryResult("", {"clarify": question}, objects.iloc[0:0].copy(), 0, question, source="reglas")
    user = text
    last_error = ""
    for attempt in (1, 2):
        start = time.perf_counter()
        try:
            raw = provider.generate_structured(QUERY_SYSTEM, user, FILTER_SCHEMA)
            filt = parse_filter(raw, vocab)
            if "clarify" in filt:
                if rule_filter(text, vocab) is None:
                    _log(results_dir, provider, start, ok=True)
                    return QueryResult(
                        interpreted="",
                        filt=filt,
                        rows=objects.iloc[0:0].copy(),
                        attempts=attempt,
                        clarify=filt["clarify"],
                    )
                raise FilterError(
                    "la consulta contiene un filtro derivable; traduce eso a "
                    "campos en vez de pedir aclaración"
                )
            inferred = rule_filter(text, vocab)
            if (
                inferred is not None
                and inferred.get("feature") == "has-spiral-arms-euclid_no"
                and filt.get("feature") != "has-spiral-arms-euclid_no"
            ):
                raise FilterError("la consulta pide ausencia de brazos espirales")
            rows = execute(filt, objects, embeddings, cfg)
        except FilterError as exc:
            last_error = str(exc)
            _log(results_dir, provider, start, ok=False, error=last_error)
            user = _retry_user(text, last_error)
            continue
        except ProviderError as exc:
            _log(results_dir, provider, start, ok=False, error=str(exc))
            raise

        _log(results_dir, provider, start, ok=True)
        return QueryResult(
            interpreted=describe(filt),
            filt=filt,
            rows=rows,
            attempts=attempt,
            clarify=None,
        )

    fallback = rule_filter(text, vocab)
    if fallback is not None:
        start = time.perf_counter()
        try:
            rows = execute(fallback, objects, embeddings, cfg)
        except FilterError as exc:
            raise QueryError(f"no se pudo interpretar la consulta: {exc}") from exc
        _log(results_dir, None, start, ok=True, kind="query_rules")
        return QueryResult(
            interpreted=describe(fallback),
            filt=fallback,
            rows=rows,
            attempts=2,
            clarify=None,
            source="reglas",
        )

    raise QueryError(f"no se pudo interpretar la consulta: {last_error}")
