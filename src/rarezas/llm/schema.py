"""Filter JSON schema, vocabulary resolution and canonical description."""

from __future__ import annotations

import math
import unicodedata

from .base import FilterError
from ..zoobot import FEATURES

ORDER_BY_VALUES = ("score", "interest", "ellipticity", "area", "flux", "size")
COLOR_VALUES = ("rojo", "azul", "blanco")
COLOR_ALIASES = {value: value for value in COLOR_VALUES} | {"neutro": "blanco"}
TIPO_VALUES = ("galaxia", "estrella")
FORMA_VALUES = (
    "redonda",
    "alargada",
    "muy_alargada",
    "asimetrica",
    "compacta",
    "difusa",
    "suave",
)

WHITELIST = (
    "order_by",
    "limit",
    "feature",
    "feature_min",
    "tipo",
    "forma",
    "score_min",
    "p_star_min",
    "p_star_max",
    "ellipticity_min",
    "ellipticity_max",
    "C_min",
    "C_max",
    "A_min",
    "A_max",
    "S_min",
    "S_max",
    "area_min",
    "area_max",
    "size_min",
    "size_max",
    "flux_min",
    "flux_max",
    "saturation_frac_min",
    "saturation_frac_max",
    "color",
    "region",
    "similar_to",
    "max_distance",
    "clarify",
)

# Numeric fields: name -> (minimum, maximum).  None means unbounded.
NUMERIC_FIELDS: dict[str, tuple[float | None, float | None]] = {
    "feature_min": (0.0, 1.0),
    "score_min": (0.0, 1.0),
    "p_star_min": (0.0, 1.0),
    "p_star_max": (0.0, 1.0),
    "ellipticity_min": (0.0, 1.0),
    "ellipticity_max": (0.0, 1.0),
    "C_min": (0.0, None),
    "C_max": (0.0, None),
    "A_min": (0.0, None),
    "A_max": (0.0, None),
    "S_min": (0.0, None),
    "S_max": (0.0, None),
    "area_min": (0.0, None),
    "area_max": (0.0, None),
    "size_min": (0.0, None),
    "size_max": (0.0, None),
    "flux_min": (0.0, None),
    "flux_max": (0.0, None),
    "saturation_frac_min": (0.0, 1.0),
    "saturation_frac_max": (0.0, 1.0),
    "max_distance": (0.0, 2.0),
}

_VOCAB_PATTERN = "^vocab:[A-Za-zÁÉÍÓÚÜÑáéíóúüñ_ ]+$"


def _numeric_schema(description: str, minimum: float | None, maximum: float | None) -> dict:
    constraints: dict = {"type": "number"}
    if minimum is not None:
        constraints["minimum"] = minimum
    if maximum is not None:
        constraints["maximum"] = maximum
    return {
        "anyOf": [
            constraints,
            {"type": "string", "pattern": _VOCAB_PATTERN},
        ],
        "description": description,
    }


def _range_schema(name: str) -> dict:
    minimum, maximum = NUMERIC_FIELDS[name]
    return _numeric_schema(
        f'{name} (number or "vocab:word")', minimum, maximum
    )


FILTER_SCHEMA: dict = {
    "type": "object",
    "properties": {
        "feature": {
            "type": "string",
            "enum": list(FEATURES),
            "description": "Zoobot feature; sorts by its joint probability. "
            + "; ".join(f"{key} = {value}" for key, value in FEATURES.items()),
        },
        "feature_min": _range_schema("feature_min"),
        "order_by": {
            "type": "string",
            "enum": [value for value in ORDER_BY_VALUES if value != "interest"],
            "description": "Descending sort column.",
        },
        "limit": {
            "type": "integer",
            "minimum": 1,
            "maximum": 200,
            "description": "Number of objects to return.",
        },
        "forma": {
            "type": "string",
            "enum": list(FORMA_VALUES),
            "description": "Shape measured from the image, not a morphological class.",
        },
        "score_min": _range_schema("score_min"),
        "ellipticity_min": _range_schema("ellipticity_min"),
        "ellipticity_max": _range_schema("ellipticity_max"),
        "C_min": _range_schema("C_min"),
        "C_max": _range_schema("C_max"),
        "A_min": _range_schema("A_min"),
        "A_max": _range_schema("A_max"),
        "S_min": _range_schema("S_min"),
        "S_max": _range_schema("S_max"),
        "area_min": _range_schema("area_min"),
        "area_max": _range_schema("area_max"),
        "size_min": _range_schema("size_min"),
        "size_max": _range_schema("size_max"),
        "flux_min": _range_schema("flux_min"),
        "flux_max": _range_schema("flux_max"),
        "saturation_frac_min": _range_schema("saturation_frac_min"),
        "saturation_frac_max": _range_schema("saturation_frac_max"),
        "color": {
            "type": "string",
            "enum": list(COLOR_VALUES),
            "description": (
                "Dominant tint: rojo (red), azul (blue) or blanco (white/neutral)."
            ),
        },
        "region": {
            "type": "object",
            "properties": {
                "x": {
                    "type": "array",
                    "items": {"type": "number", "minimum": 0, "maximum": 1},
                    "minItems": 2,
                    "maxItems": 2,
                },
                "y": {
                    "type": "array",
                    "items": {"type": "number", "minimum": 0, "maximum": 1},
                    "minItems": 2,
                    "maxItems": 2,
                },
            },
            "required": ["x", "y"],
            "additionalProperties": False,
            "description": (
                "Fractions of width and height; x=0 is left, y=0 is top. "
                "The bottom-right corner is x [0.5, 1], y [0.5, 1]."
            ),
        },
        "similar_to": {
            "type": "integer",
            "minimum": 1,
            "description": (
                "oid of the reference object. Sorts by ascending cosine "
                "distance; combine with max_distance to limit the radius."
            ),
        },
        "max_distance": {
            "type": "number",
            "minimum": 0,
            "maximum": 2,
            "description": (
                "Maximum cosine distance (0 = identical, 2 = opposite) when "
                "similar_to is used."
            ),
        },
        "clarify": {
            "type": "string",
            "minLength": 1,
            "description": (
                "Question for the user, alone and without other fields, only "
                "when the query does not mention shape, color, region, number or reference."
            ),
        },
    },
    "additionalProperties": False,
}

# Field order used by describe(); mirrors FILTER_SCHEMA.properties.
_DESCRIBE_ORDER = (
    "score_min",
    "p_star_min",
    "p_star_max",
    "ellipticity_min",
    "ellipticity_max",
    "C_min",
    "C_max",
    "A_min",
    "A_max",
    "S_min",
    "S_max",
    "area_min",
    "area_max",
    "size_min",
    "size_max",
    "flux_min",
    "flux_max",
    "saturation_frac_min",
    "saturation_frac_max",
    "color",
    "region",
    "similar_to",
    "max_distance",
)

_LABELS = {
    "score": "score",
    "p_star": "star probability",
    "ellipticity": "ellipticity",
    "C": "C",
    "A": "A",
    "S": "S",
    "area": "area",
    "size": "size",
    "flux": "flux",
    "saturation_frac": "saturated fraction",
}

_COLOR_NAMES = {"rojo": "red", "azul": "blue", "blanco": "white"}


def canon_word(s: str) -> str:
    """NFKD, no accents, lowercase and underscores for spaces."""
    decomposed = unicodedata.normalize("NFKD", str(s))
    without_marks = "".join(c for c in decomposed if not unicodedata.combining(c))
    return "_".join(without_marks.lower().split())


def _vocab_index(vocab: dict) -> dict[str, dict]:
    return {canon_word(key): value for key, value in vocab.items()}


def _resolve_vocab(field: str, value: str, index: dict[str, dict]) -> float:
    word = value.split(":", 1)[1].strip()
    entry = index.get(canon_word(word))
    if entry is None:
        raise FilterError(f'word "{word}" does not exist in the vocabulary')
    if field not in entry:
        raise FilterError(f'word "{word}" does not define field {field}')
    return entry[field]


def _preset(
    field: str, value, allowed: tuple[str, ...], index: dict[str, dict]
) -> dict[str, float]:
    """Expand a named preset such as ``forma: alargada`` into numeric bounds."""
    if not isinstance(value, str):
        raise FilterError(f"{field} must be a string")
    word = canon_word(value)
    if word not in allowed:
        raise FilterError(f"{field} must be one of {', '.join(allowed)}")
    entry = index.get(word)
    if entry is None:
        raise FilterError(f'word "{value}" does not exist in the vocabulary')
    fields: dict[str, float] = {}
    for name, number in entry.items():
        if name in NUMERIC_FIELDS:
            fields[name] = _number(name, number, index)
    if not fields:
        raise FilterError(f'word "{value}" does not define any measurement')
    return fields


def _number(field: str, value, vocab_index: dict[str, dict]) -> float:
    if isinstance(value, str):
        if value.strip().startswith("vocab:"):
            value = _resolve_vocab(field, value, vocab_index)
        else:
            raise FilterError(f"{field} must be a number")
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise FilterError(f"{field} must be a number")
    number = float(value)
    if not math.isfinite(number):
        raise FilterError(f"{field} must be a finite number")
    minimum, maximum = NUMERIC_FIELDS[field]
    if minimum is not None and number < minimum:
        raise FilterError(f"{field} must be ≥ {minimum:g}")
    if maximum is not None and number > maximum:
        raise FilterError(f"{field} must be ≤ {maximum:g}")
    return number


def _integer(field: str, value, minimum: int) -> int:
    if isinstance(value, bool):
        raise FilterError(f"{field} must be an integer")
    if isinstance(value, float) and value.is_integer():
        value = int(value)
    if not isinstance(value, int):
        raise FilterError(f"{field} must be an integer")
    if value < minimum:
        raise FilterError(f"{field} must be ≥ {minimum}")
    return value


def _region(value) -> dict[str, list[float]]:
    if not isinstance(value, dict) or set(value) != {"x", "y"}:
        raise FilterError("region must have exactly x and y")
    resolved: dict[str, list[float]] = {}
    for axis in ("x", "y"):
        pair = value[axis]
        if not isinstance(pair, (list, tuple)) or len(pair) != 2:
            raise FilterError(f"region.{axis} must be [start, end]")
        try:
            low, high = float(pair[0]), float(pair[1])
        except (TypeError, ValueError) as exc:
            raise FilterError(f"region.{axis} must contain numbers") from exc
        if not (math.isfinite(low) and math.isfinite(high)):
            raise FilterError(f"region.{axis} must contain finite numbers")
        if not (0.0 <= low <= 1.0 and 0.0 <= high <= 1.0):
            raise FilterError(f"region.{axis} must be within [0, 1]")
        if low > high:
            raise FilterError(f"region.{axis} is inverted")
        resolved[axis] = [low, high]
    return resolved


def parse_filter(raw: dict, vocab: dict) -> dict:
    """Validate ``raw`` against the whitelist and resolve ``vocab:`` words."""
    if not isinstance(raw, dict):
        raise FilterError("the filter must be a JSON object")
    unknown = [key for key in raw if key not in WHITELIST]
    if unknown:
        raise FilterError(
            f"field not allowed: {', '.join(sorted(unknown))}; "
            f"allowed fields are: {', '.join(WHITELIST)}"
        )

    if "clarify" in raw:
        question = raw["clarify"]
        if not isinstance(question, str) or not question.strip():
            raise FilterError("clarify must be a question")
        # A question mixed with real filters is noise: the filters are usable,
        # so keep them instead of discarding the whole interpretation.
        if set(raw) == {"clarify"}:
            return {"clarify": question.strip()}

    vocab_index = _vocab_index(vocab)
    resolved: dict = {}
    for field in WHITELIST:
        if field in ("clarify", "tipo", "forma") or field not in raw:
            continue
        value = raw[field]
        if field in NUMERIC_FIELDS:
            resolved[field] = _number(field, value, vocab_index)
        elif field == "limit":
            limit = _integer(field, value, 1)
            if limit > 200:
                raise FilterError("limit must be ≤ 200")
            resolved[field] = limit
        elif field == "similar_to":
            resolved[field] = _integer(field, value, 1)
        elif field == "order_by":
            if value not in ORDER_BY_VALUES:
                raise FilterError(
                    f"order_by must be one of {', '.join(ORDER_BY_VALUES)}"
                )
            resolved[field] = value
        elif field == "feature":
            if not isinstance(value, str) or value not in FEATURES:
                raise FilterError("unknown Zoobot feature")
            resolved[field] = value
        elif field == "color":
            if not isinstance(value, str) or canon_word(value) not in COLOR_ALIASES:
                raise FilterError(
                    f"color must be one of {', '.join(COLOR_VALUES)}"
                )
            resolved[field] = COLOR_ALIASES[canon_word(value)]
        elif field == "region":
            resolved[field] = _region(value)

    # similar_to defines its own order; a model-added order_by would reorder
    # the result by score and hide the nearest neighbours.
    if "similar_to" in resolved:
        resolved.pop("order_by", None)
    elif "max_distance" in resolved:
        raise FilterError("max_distance only makes sense with similar_to")
    if "feature_min" in resolved and "feature" not in resolved:
        raise FilterError("feature_min requires feature")
    if "feature" in resolved and resolved.get("order_by", "score") != "score":
        raise FilterError("a Zoobot feature requires sorting by its probability")

    for field, allowed in (("tipo", TIPO_VALUES), ("forma", FORMA_VALUES)):
        if field not in raw:
            continue
        for name, number in _preset(
            field, raw[field], allowed, vocab_index
        ).items():
            current = resolved.get(name)
            if current is None:
                resolved[name] = number
            elif name.endswith("_min"):
                resolved[name] = max(current, number)
            else:
                resolved[name] = min(current, number)

    for family in (
        "ellipticity", "C", "A", "S", "p_star",
        "area", "size", "flux", "saturation_frac",
    ):
        low = resolved.get(f"{family}_min")
        high = resolved.get(f"{family}_max")
        if low is not None and high is not None and low > high:
            raise FilterError(f"{family}_min cannot exceed {family}_max")
    return resolved


def _fmt(value: float) -> str:
    return f"{value:g}"


def describe(filt: dict) -> str:
    """Deterministic English sentence for the resolved filter."""
    order_by = filt.get("order_by", "score")
    limit = filt.get("limit")
    target = filt.get("similar_to")
    if target is not None:
        base = f"the {limit} objects most similar" if limit else "the objects most similar"
        base += f" to object {target}"
    elif "feature" in filt:
        base = f"the {limit} objects" if limit else "the objects"
        base += f" sorted by {FEATURES[filt['feature']]}"
    elif order_by == "score":
        base = f"the {limit} objects with the highest primary confidence" if limit else "the objects with the highest primary confidence"
    else:
        qualifier = {
            "area": "largest",
            "size": "largest",
            "flux": "brightest",
            "ellipticity": "most elongated",
            "interest": "most interesting",
        }.get(order_by, f"sorted by {_LABELS.get(order_by, order_by)}")
        base = f"the {limit} {qualifier}" if limit else f"the {qualifier}"

    conditions: list[str] = []
    if "feature_min" in filt:
        conditions.append(f"joint probability ≥ {_fmt(filt['feature_min'])}")
    if "score_min" in filt:
        conditions.append(f"score ≥ {_fmt(filt['score_min'])}")
    for family in (
        "ellipticity", "C", "A", "S", "p_star",
        "area", "size", "flux", "saturation_frac",
    ):
        low = filt.get(f"{family}_min")
        high = filt.get(f"{family}_max")
        label = _LABELS[family]
        if low is not None and high is not None:
            conditions.append(f"{label} between {_fmt(low)} and {_fmt(high)}")
        elif low is not None:
            conditions.append(f"{label} ≥ {_fmt(low)}")
        elif high is not None:
            conditions.append(f"{label} ≤ {_fmt(high)}")
    if "max_distance" in filt:
        conditions.append(f"distance ≤ {_fmt(filt['max_distance'])}")
    if "color" in filt:
        conditions.append(f"color {_COLOR_NAMES.get(filt['color'], filt['color'])}")
    if "region" in filt:
        x0, x1 = filt["region"]["x"]
        y0, y1 = filt["region"]["y"]
        conditions.append(
            f"in region x [{_fmt(x0)}, {_fmt(x1)}] "
            f"and y [{_fmt(y0)}, {_fmt(y1)}]"
        )

    if not conditions:
        return base
    return f"{base} with {', '.join(conditions)}"
