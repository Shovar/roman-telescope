"""Natural-language query: model output, validated filter, rows."""

from __future__ import annotations

import re
import time
from dataclasses import dataclass
from pathlib import Path

import pandas as pd

from .base import FilterError, LLMProvider, ProviderError, QueryError
from .execute import execute
from .prompts import QUERY_SYSTEM
from .registry import record_call
from .schema import FILTER_SCHEMA, describe, parse_filter


@dataclass
class QueryResult:
    interpreted: str
    filt: dict
    rows: pd.DataFrame
    attempts: int
    clarify: str | None


# Any of these words already gives the model something concrete to filter, so
# asking for clarification instead is a wrong answer and deserves the retry.
_CONCRETE_CUE = re.compile(
    r"\b(rojo|roja|rojos|rojas|azul|azules|blanco|blanca|blancos|blancas|"
    r"neutro|neutra|alargad[oa]s?|redond[oa]s?|asim[eé]tric[oa]s?|"
    r"compact[oa]s?|difus[oa]s?|suave[s]?|eliptic[oa]s?|espirales?|"
    r"irregular(es)?|izquierd[ao]|derech[oa]|arriba|abajo|esquina|mitad|"
    r"centro|regi[oó]n|parecid[oa]s?|similares?|puntuaci[oó]n|score)\b|\d",
    re.IGNORECASE,
)


def _has_concrete_cue(text: str) -> bool:
    return bool(_CONCRETE_CUE.search(text))


def _retry_user(text: str, error: str) -> str:
    return (
        f"{text}\n\n"
        f"Tu respuesta falló la validación: {error}. "
        "Devuelve solo el JSON corregido."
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
    """Turn ``text`` into a validated filter and execute it, retrying once."""
    user = text
    last_error = ""
    for attempt in (1, 2):
        start = time.perf_counter()
        try:
            raw = provider.generate_structured(QUERY_SYSTEM, user, FILTER_SCHEMA)
            filt = parse_filter(raw, vocab)
            if "clarify" in filt and _has_concrete_cue(text):
                raise FilterError(
                    "la consulta menciona una forma, color, zona, número o "
                    "referencia; traduce eso a filtros en vez de pedir aclaración"
                )
            rows = None if "clarify" in filt else execute(
                filt, objects, embeddings, cfg
            )
        except FilterError as exc:
            last_error = str(exc)
            record_call(
                results_dir,
                provider=provider.name,
                model=provider.model,
                kind="query",
                latency_s=time.perf_counter() - start,
                ok=False,
                error=last_error,
            )
            user = _retry_user(text, last_error)
            continue
        except ProviderError as exc:
            record_call(
                results_dir,
                provider=provider.name,
                model=provider.model,
                kind="query",
                latency_s=time.perf_counter() - start,
                ok=False,
                error=str(exc),
            )
            raise

        record_call(
            results_dir,
            provider=provider.name,
            model=provider.model,
            kind="query",
            latency_s=time.perf_counter() - start,
            ok=True,
        )
        if "clarify" in filt:
            return QueryResult(
                interpreted="",
                filt=filt,
                rows=objects.iloc[0:0].copy(),
                attempts=attempt,
                clarify=filt["clarify"],
            )
        return QueryResult(
            interpreted=describe(filt),
            filt=filt,
            rows=rows,
            attempts=attempt,
            clarify=None,
        )

    raise QueryError(f"no se pudo interpretar la consulta: {last_error}")
