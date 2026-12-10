"""Deterministic query fallback: no model, only the common phrasings.

The LLM stays the primary interpreter.  This parser covers what a 3B model
regularly gets wrong (colours, shapes, "top N", "parecido al 42") so a failed
interpretation still gives the user a usable filter instead of an error.
"""

from __future__ import annotations

import re
import unicodedata

from .schema import parse_filter

_COLORS = (
    ("roj", "rojo"),
    ("azul", "azul"),
    ("blanc", "blanco"),
    ("neutr", "blanco"),
)

_FORMS = (
    ("muy alargada", "muy_alargada"),
    ("muy asimetrica", "asimetrica"),
    ("alargada", "alargada"),
    ("redonda", "redonda"),
    ("asimetrica", "asimetrica"),
    ("compacta", "compacta"),
    ("difusa", "difusa"),
    ("suave", "suave"),
)

_LIMIT_PATTERNS = (
    re.compile(r"\b(?:top|las|los)\s+(\d{1,3})\b"),
    re.compile(r"\b(\d{1,3})\s+(?:objetos?|galaxias?|estrellas?|raras?|raros?|mas)\b"),
    re.compile(r"muestrame\s+(\d{1,3})\b"),
)


def _plain(text: str) -> str:
    decomposed = unicodedata.normalize("NFKD", str(text))
    return "".join(c for c in decomposed if not unicodedata.combining(c)).lower()


def _limit(text: str) -> int | None:
    for pattern in _LIMIT_PATTERNS:
        match = pattern.search(text)
        if match:
            return max(1, min(200, int(match.group(1))))
    return None


def _region(text: str) -> dict[str, list[float]] | None:
    low, high = "inferior" in text, "superior" in text or "arriba" in text
    left, right = "izquierda" in text, "derecha" in text
    if low and right:
        return {"x": [0.5, 1.0], "y": [0.5, 1.0]}
    if low and left:
        return {"x": [0.0, 0.5], "y": [0.5, 1.0]}
    if high and right:
        return {"x": [0.5, 1.0], "y": [0.0, 0.5]}
    if high and left:
        return {"x": [0.0, 0.5], "y": [0.0, 0.5]}
    if "centro" in text:
        return {"x": [0.33, 0.67], "y": [0.33, 0.67]}
    if left:
        return {"x": [0.0, 0.5], "y": [0.0, 1.0]}
    if right:
        return {"x": [0.5, 1.0], "y": [0.0, 1.0]}
    if high:
        return {"x": [0.0, 1.0], "y": [0.0, 0.5]}
    if low:
        return {"x": [0.0, 1.0], "y": [0.5, 1.0]}
    return None


def rule_filter(text: str, vocab: dict) -> dict | None:
    """Best-effort filter for a Spanish query, or ``None`` if nothing matches."""
    plain = _plain(text)
    raw: dict = {}

    similar = re.search(
        r"(?:parecid\w*|similar\w*|como)\s+"
        r"(?:a\s+la\s+|al\s+|a\s+)?(?:objeto\s+)?#?(\d+)\b",
        plain,
    )
    if similar:
        raw["similar_to"] = int(similar.group(1))
        if "muy" in plain:
            raw["max_distance"] = 0.3

    if re.search(r"\bestrellas?\b", plain):
        raw["tipo"] = "estrella"
    elif re.search(r"\bgalaxias?\b", plain):
        raw["tipo"] = "galaxia"

    for needle, forma in _FORMS:
        if needle in plain:
            raw.setdefault("forma", forma)
            break

    for needle, color in _COLORS:
        if needle in plain:
            raw["color"] = color
            break

    region = _region(plain)
    if region:
        raw["region"] = region

    if "saturad" in plain:
        raw["saturation_frac_min"] = 0.05

    limit = _limit(plain)
    if limit is not None:
        raw["limit"] = limit

    if re.search(r"\b(interesant|llamativ|bonit|vistos|curios)", plain):
        raw["order_by"] = "interest"
    elif re.search(r"\b(mas\s+)?brillante", plain):
        raw["order_by"] = "flux"
    elif re.search(r"\b(mas\s+)?grande", plain):
        raw["order_by"] = "area"
    else:
        raw["order_by"] = "score"

    semantic = raw.get("order_by") == "interest" or any(
        key in raw
        for key in ("tipo", "forma", "color", "region", "similar_to", "saturation_frac_min")
    )
    # "busca cosas raras" carries no filter at all: let the model ask back.
    if not semantic and "limit" not in raw:
        return None
    return parse_filter(raw, vocab)
