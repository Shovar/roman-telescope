"""Deterministic query fallback: no model, only the common phrasings.

The LLM stays the primary interpreter.  This parser covers what a 3B model
regularly gets wrong (colours, shapes, "top N", "similar to object 42") so a
failed interpretation still gives the user a usable filter instead of an error.
"""

from __future__ import annotations

import re
import unicodedata

from .schema import parse_filter

_COLORS = (
    (re.compile(r"\bred\b"), "rojo"),
    (re.compile(r"\bblue\b"), "azul"),
    (re.compile(r"\bwhite\b"), "blanco"),
    (re.compile(r"\bneutral\b"), "blanco"),
)

_FORMS = (
    ("very elongated", "muy_alargada"),
    ("very asymmetric", "asimetrica"),
    ("elongated", "alargada"),
    ("round", "redonda"),
    ("asymmetric", "asimetrica"),
    ("compact", "compacta"),
    ("diffuse", "difusa"),
    ("smooth", "suave"),
)

_LIMIT_PATTERNS = (
    re.compile(r"\b(?:top|first)\s+(\d{1,3})\b"),
    re.compile(r"\b(\d{1,3})\s+(?:objects?|galaxies?|stars?|largest|brightest)\b"),
    re.compile(r"\bshow(?:\s+me)?\s+(\d{1,3})\b"),
)


def _plain(text: str) -> str:
    decomposed = unicodedata.normalize("NFKD", str(text))
    return "".join(c for c in decomposed if not unicodedata.combining(c)).lower()


_FEATURE_WORDS = (
    "spiral", "bar", "bulge", "edge", "merger", "interaction", "clump", "star",
)


def unsupported_features(text: str) -> bool:
    plain = _plain(text)
    if "ring" in plain:
        return True
    count = sum(word in plain for word in _FEATURE_WORDS)
    if "bulge" in plain and "edge" in plain:
        count -= 1
    return count > 1


def feature_order_conflict(text: str) -> bool:
    plain = _plain(text)
    return (
        any(word in plain for word in _FEATURE_WORDS)
        and bool(re.search(r"\b(?:brightest|largest|more\s+(?:area|flux|size))\b", plain))
    )


def _limit(text: str) -> int | None:
    for pattern in _LIMIT_PATTERNS:
        match = pattern.search(text)
        if match:
            return max(1, min(200, int(match.group(1))))
    return None


def _region(text: str) -> dict[str, list[float]] | None:
    low = bool(re.search(r"\b(?:bottom|lower)\b", text))
    high = bool(re.search(r"\b(?:top|upper)\b", text))
    left = bool(re.search(r"\bleft\b", text))
    right = bool(re.search(r"\bright\b", text))
    if low and right:
        return {"x": [0.5, 1.0], "y": [0.5, 1.0]}
    if low and left:
        return {"x": [0.0, 0.5], "y": [0.5, 1.0]}
    if high and right:
        return {"x": [0.5, 1.0], "y": [0.0, 0.5]}
    if high and left:
        return {"x": [0.0, 0.5], "y": [0.0, 0.5]}
    if re.search(r"\b(?:center|centre|middle)\b", text):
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
    """Best-effort filter for an English query, or ``None`` if nothing matches."""
    plain = _plain(text)
    raw: dict = {}
    if re.search(r"\b(?:rar(?:e|er|es|est|ity)|anomal\w*)\b", plain) or unsupported_features(text):
        return None

    similar = re.search(
        r"(?:similar|like|resembling)\s+"
        r"(?:to\s+)?(?:the\s+)?(?:object\s+)?#?(\d+)\b",
        plain,
    )
    if similar:
        raw["similar_to"] = int(similar.group(1))
        if "very" in plain:
            raw["max_distance"] = 0.3

    if "spiral" in plain:
        no_arms = re.search(
            r"\b(?:without|no|not)\s+(?:having\s+)?(?:spiral\s+)?(?:arms?|spiral\s+arms?)\b",
            plain,
        )
        if re.search(r"\b(?:without|no|not)\b", plain) and not no_arms:
            return None
        raw["feature"] = "has-spiral-arms-euclid_no" if no_arms else "has-spiral-arms-euclid_yes"
    elif "strong bar" in plain:
        raw["feature"] = "bar-euclid_strong"
    elif "weak bar" in plain:
        raw["feature"] = "bar-euclid_weak"
    elif re.search(r"\bstars?\b", plain):
        raw["feature"] = "problem-euclid_star"
    if "feature" in raw and re.search(r"\b(?:without|no|not)\b", plain) and "spiral" not in plain:
        return None
    if re.search(r"\bgalax(?:y|ies)\b", plain) and "feature" not in raw:
        return None

    for needle, forma in _FORMS:
        if needle in plain:
            raw.setdefault("forma", forma)
            break

    for pattern, color in _COLORS:
        if pattern.search(plain):
            raw["color"] = color
            break

    region = _region(plain)
    if region:
        raw["region"] = region

    if "saturated" in plain:
        raw["saturation_frac_min"] = 0.05

    limit = _limit(plain)
    if limit is not None:
        raw["limit"] = limit

    if re.search(r"\b(?:more\s+)?brighter\b|\bbrightest\b", plain):
        raw["order_by"] = "flux"
    elif re.search(r"\b(?:more\s+)?larger\b|\blargest\b|\bbigger\b|\bbiggest\b", plain):
        raw["order_by"] = "area"
    else:
        raw["order_by"] = "score"
    if "feature" in raw and raw["order_by"] != "score":
        return None

    semantic = any(
        key in raw
        for key in ("feature", "forma", "color", "region", "similar_to", "saturation_frac_min")
    )
    # "find rare things" carries no filter at all: let the model ask back.
    if not semantic and "limit" not in raw:
        return None
    return parse_filter(raw, vocab)
