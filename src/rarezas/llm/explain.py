"""Grounded explanations built from an object sheet, with a numeric guard."""

from __future__ import annotations

import json
import re
from datetime import datetime, timezone
from hashlib import sha256
from pathlib import Path
from time import perf_counter

import numpy as np
import pandas as pd

from ..tables import read_parquet, write_parquet
from ..zoobot import FEATURES, read_classified_objects
from .base import ExplainError, ProviderError
from .prompts import EXPLAIN_SYSTEM
from .registry import record_call

MAX_WORDS = 80
MIN_WORDS = 40
MORPH_FIELDS = ("C", "A", "S", "ellipticity")
FLAG_WORDS = {1: "borde", 2: "saturado", 4: "solape"}
_NUMBER = re.compile(r"-?\d+(?:[.,]\d+)?")


def _deviation(values: np.ndarray, value: float) -> float:
    median = float(np.median(values))
    mad = float(np.median(np.abs(values - median)))
    scale = max(1.4826 * mad, 1e-6)
    return (value - median) / scale


def _flags(value) -> list[str]:
    try:
        number = int(value)
    except (TypeError, ValueError):
        return []
    return [word for bit, word in FLAG_WORDS.items() if number & bit]


def _as_list(value) -> list:
    if value is None or (isinstance(value, float) and np.isnan(value)):
        return []
    if isinstance(value, (list, tuple, np.ndarray)):
        return list(value)
    return []


def _neighbors(row: pd.Series) -> list[dict]:
    oids = _as_list(row.get("neighbors"))
    distances = _as_list(row.get("neighbor_dist"))
    pairs = []
    for index, oid in enumerate(oids[:3]):
        distance = distances[index] if index < len(distances) else float("nan")
        pairs.append({"oid": int(oid), "distance": round(float(distance), 3)})
    return pairs


def build_payload(row: pd.Series, objects: pd.DataFrame) -> dict:
    """Only the sheet's data: parameters, two deviations and three neighbours."""
    deviations = []
    for field in MORPH_FIELDS:
        values = objects[field].to_numpy(dtype=float)
        deviations.append(
            (field, abs(_deviation(values, float(row[field]))))
        )
    top = sorted(deviations, key=lambda item: item[1], reverse=True)[:2]

    color_index = float(row.get("color_index", 0.0) or 0.0)
    if color_index > 0.05:
        color = "rojo"
    elif color_index < -0.05:
        color = "azul"
    else:
        color = "neutro"

    return {
        "oid": int(row["oid"]),
        "score": float(row["score"]),
        "clasificacion": FEATURES.get(row.get("morphology"), "no disponible"),
        "caracteristicas": {
            title: float(row[key]) for key, title in FEATURES.items()
            if key in row and pd.notna(row[key])
        },
        "morph_deviation": [
            {
                "field": field,
                "value": round(float(row[field]), 2),
                "z": round(float(z), 2),
            }
            for field, z in top
        ],
        "neighbors": _neighbors(row),
        "flags": _flags(row.get("flags", 0)),
        "area": float(row.get("area", 0.0) or 0.0),
        "ellipticity": float(row.get("ellipticity", 0.0) or 0.0),
        "color": color,
    }


def _payload_numbers(value) -> list[float]:
    if isinstance(value, dict):
        return [n for item in value.values() for n in _payload_numbers(item)]
    if isinstance(value, (list, tuple)):
        return [n for item in value for n in _payload_numbers(item)]
    if isinstance(value, bool):
        return []
    if isinstance(value, (int, float)):
        return [float(value)]
    return []


def unsupported_numbers(text: str, payload: dict) -> list[str]:
    """Numeric tokens in ``text`` that do not come from ``payload``."""
    accepted: set[float] = set()
    for number in _payload_numbers(payload):
        accepted.update(
            (
                round(number, 2),
                round(number * 100.0, 2),
                round(-number, 2),
            )
        )
    bad = []
    for token in _NUMBER.findall(text):
        try:
            number = round(float(token.replace(",", ".")), 2)
        except ValueError:
            continue
        if not any(abs(number - value) <= 1e-9 for value in accepted):
            bad.append(token)
    return bad


def _input_hash(payload: dict, provider) -> str:
    canonical = json.dumps(
        {
            "payload": payload,
            "provider": provider.name,
            "model": provider.model,
        },
        sort_keys=True,
        ensure_ascii=False,
    )
    return sha256(canonical.encode("utf-8")).hexdigest()


def _read_cache(path: Path) -> pd.DataFrame:
    if path.exists():
        return read_parquet(path)
    return pd.DataFrame(
        columns=["oid", "text", "provider", "model", "input_hash", "created_at"]
    )


def _validation_error(text: str, payload: dict) -> str | None:
    words = text.split()
    if len(words) > MAX_WORDS:
        return f"la explicación tiene {len(words)} palabras; el máximo es {MAX_WORDS}"
    if len(words) < MIN_WORDS:
        return f"la explicación tiene {len(words)} palabras; el mínimo es {MIN_WORDS}"
    bad = unsupported_numbers(text, payload)
    if bad:
        return f"cifras que no están en la ficha: {', '.join(bad)}"
    return None


def explain(
    oid: int, run, provider, cfg: dict, results_dir: Path
) -> str:
    """Explain one object, reusing the cache and retrying once on failure."""
    objects = read_classified_objects(run)
    selected = objects[objects["oid"] == int(oid)]
    if selected.empty:
        raise ExplainError(f"no existe el objeto {oid}")
    row = selected.iloc[0]
    payload = build_payload(row, objects)
    input_hash = _input_hash(payload, provider)

    cache = _read_cache(run.explanations)
    if not cache.empty:
        match = cache[
            (cache["oid"] == int(oid))
            & (cache["provider"] == provider.name)
            & (cache["model"] == provider.model)
            & (cache["input_hash"] == input_hash)
        ]
        if not match.empty:
            return str(match.iloc[0]["text"])

    body = json.dumps(payload, ensure_ascii=False)
    user = body
    reason = ""
    for attempt in (1, 2):
        start = perf_counter()
        try:
            text = provider.generate_text(EXPLAIN_SYSTEM, user, MAX_WORDS)
            reason = _validation_error(text, payload) or ""
        except ProviderError as exc:
            record_call(
                results_dir,
                provider=provider.name,
                model=provider.model,
                kind="explanation",
                latency_s=perf_counter() - start,
                ok=False,
                error=str(exc),
            )
            raise
        if not reason:
            record_call(
                results_dir,
                provider=provider.name,
                model=provider.model,
                kind="explanation",
                latency_s=perf_counter() - start,
                ok=True,
            )
            clean = " ".join(text.split())
            cache = cache[cache["oid"] != int(oid)]
            cache = pd.concat(
                [
                    cache,
                    pd.DataFrame(
                        [
                            {
                                "oid": int(oid),
                                "text": clean,
                                "provider": provider.name,
                                "model": provider.model,
                                "input_hash": input_hash,
                                "created_at": datetime.now(
                                    timezone.utc
                                ).isoformat(timespec="seconds"),
                            }
                        ]
                    ),
                ],
                ignore_index=True,
            )
            write_parquet(cache, run.explanations)
            return clean

        record_call(
            results_dir,
            provider=provider.name,
            model=provider.model,
            kind="explanation",
            latency_s=perf_counter() - start,
            ok=False,
            error=reason,
        )
        user = (
            f"{body}\n\nTu respuesta falló la validación: {reason}. "
            "Corrige y responde de nuevo."
        )

    raise ExplainError(f"no se pudo generar una explicación válida: {reason}")


def _table(payload: dict) -> list[str]:
    lines = [
        "| campo | valor |",
        "|---|---|",
        f"| clasificación principal | {payload['clasificacion']} |",
        f"| confianza principal | {payload['score']:.3f} |",
        "| z mayor | " + ", ".join(
            f"{item['field']} {item['z']:+.2f}"
            for item in payload["morph_deviation"]
        ) + " |",
        f"| área / elipticidad | {payload['area']:.1f} / "
        f"{payload['ellipticity']:.2f} |",
        f"| color | {payload['color']} |",
        f"| flags | {', '.join(payload['flags']) or 'ninguno'} |",
        "| vecinos | " + ", ".join(
            f"{item['oid']} ({item['distance']:.3f})"
            for item in payload["neighbors"]
        ) + " |",
    ]
    return lines


def eval_explanations(
    run, provider, cfg: dict, results_dir: Path, top: int = 20
) -> Path:
    """Write the top-N explanations with a blank manual review slot."""
    objects = read_classified_objects(run)
    ranked = objects.nlargest(top, "score")
    lines = [f"# Explicaciones — {run.root.name}", ""]
    for _, row in ranked.iterrows():
        oid = int(row["oid"])
        payload = build_payload(row, objects)
        lines.append(f"## oid {oid} — score {payload['score']:.3f}")
        lines.append("")
        lines.extend(_table(payload))
        lines.append("")
        try:
            text = explain(oid, run, provider, cfg, results_dir)
            lines.append(text)
        except ExplainError as exc:
            lines.append(f"_(sin explicación: {exc})_")
        lines += ["", "**Revisión:**", ""]

    results_dir = Path(results_dir)
    results_dir.mkdir(parents=True, exist_ok=True)
    out = results_dir / f"{run.root.name}-explanations.md"
    out.write_text("\n".join(lines), encoding="utf-8")
    return out
