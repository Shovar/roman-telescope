"""Filter JSON schema, vocabulary resolution and canonical description."""

from __future__ import annotations

import math
import unicodedata

from .base import FilterError

ORDER_BY_VALUES = ("score", "ellipticity", "area")
COLOR_VALUES = ("rojo", "azul")

WHITELIST = (
    "order_by",
    "limit",
    "score_min",
    "ellipticity_min",
    "ellipticity_max",
    "C_min",
    "C_max",
    "A_min",
    "A_max",
    "S_min",
    "S_max",
    "color",
    "region",
    "similar_to",
    "clarify",
)

# Numeric fields: name -> (minimum, maximum).  None means unbounded.
NUMERIC_FIELDS: dict[str, tuple[float | None, float | None]] = {
    "score_min": (0.0, 1.0),
    "ellipticity_min": (0.0, 1.0),
    "ellipticity_max": (0.0, 1.0),
    "C_min": (0.0, None),
    "C_max": (0.0, None),
    "A_min": (0.0, None),
    "A_max": (0.0, None),
    "S_min": (0.0, None),
    "S_max": (0.0, None),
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
        f"{name} (número o «vocab:palabra»)", minimum, maximum
    )


FILTER_SCHEMA: dict = {
    "type": "object",
    "properties": {
        "order_by": {
            "type": "string",
            "enum": list(ORDER_BY_VALUES),
            "description": "Columna de ordenación descendente.",
        },
        "limit": {
            "type": "integer",
            "minimum": 1,
            "maximum": 200,
            "description": "Número de objetos a devolver.",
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
        "color": {
            "type": "string",
            "enum": list(COLOR_VALUES),
            "description": "Tono dominante del objeto.",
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
            "description": "Fracciones del ancho y alto de la imagen.",
        },
        "similar_to": {
            "type": "integer",
            "minimum": 1,
            "description": "oid del objeto de referencia.",
        },
        "clarify": {
            "type": "string",
            "minLength": 1,
            "description": "Pregunta al usuario cuando la consulta es ambigua.",
        },
    },
    "additionalProperties": False,
}

# Field order used by describe(); mirrors FILTER_SCHEMA.properties.
_DESCRIBE_ORDER = (
    "score_min",
    "ellipticity_min",
    "ellipticity_max",
    "C_min",
    "C_max",
    "A_min",
    "A_max",
    "S_min",
    "S_max",
    "color",
    "region",
    "similar_to",
)

_LABELS = {
    "score": "score",
    "ellipticity": "elipticidad",
    "C": "C",
    "A": "A",
    "S": "S",
}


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
        raise FilterError(f"la palabra «{word}» no existe en el vocabulario")
    if field not in entry:
        raise FilterError(f"la palabra «{word}» no define el campo {field}")
    return entry[field]


def _number(field: str, value, vocab_index: dict[str, dict]) -> float:
    if isinstance(value, str):
        if value.strip().startswith("vocab:"):
            value = _resolve_vocab(field, value, vocab_index)
        else:
            raise FilterError(f"{field} debe ser un número")
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise FilterError(f"{field} debe ser un número")
    number = float(value)
    if not math.isfinite(number):
        raise FilterError(f"{field} debe ser un número finito")
    minimum, maximum = NUMERIC_FIELDS[field]
    if minimum is not None and number < minimum:
        raise FilterError(f"{field} debe ser ≥ {minimum:g}")
    if maximum is not None and number > maximum:
        raise FilterError(f"{field} debe ser ≤ {maximum:g}")
    return number


def _integer(field: str, value, minimum: int) -> int:
    if isinstance(value, bool):
        raise FilterError(f"{field} debe ser un entero")
    if isinstance(value, float) and value.is_integer():
        value = int(value)
    if not isinstance(value, int):
        raise FilterError(f"{field} debe ser un entero")
    if value < minimum:
        raise FilterError(f"{field} debe ser ≥ {minimum}")
    return value


def _region(value) -> dict[str, list[float]]:
    if not isinstance(value, dict) or set(value) != {"x", "y"}:
        raise FilterError("region debe tener exactamente x e y")
    resolved: dict[str, list[float]] = {}
    for axis in ("x", "y"):
        pair = value[axis]
        if not isinstance(pair, (list, tuple)) or len(pair) != 2:
            raise FilterError(f"region.{axis} debe ser [inicio, fin]")
        try:
            low, high = float(pair[0]), float(pair[1])
        except (TypeError, ValueError) as exc:
            raise FilterError(f"region.{axis} debe contener números") from exc
        if not (math.isfinite(low) and math.isfinite(high)):
            raise FilterError(f"region.{axis} debe contener números finitos")
        if not (0.0 <= low <= 1.0 and 0.0 <= high <= 1.0):
            raise FilterError(f"region.{axis} debe estar dentro de [0, 1]")
        if low > high:
            raise FilterError(f"region.{axis} está invertida")
        resolved[axis] = [low, high]
    return resolved


def parse_filter(raw: dict, vocab: dict) -> dict:
    """Validate ``raw`` against the whitelist and resolve ``vocab:`` words."""
    if not isinstance(raw, dict):
        raise FilterError("el filtro debe ser un objeto JSON")
    unknown = [key for key in raw if key not in WHITELIST]
    if unknown:
        raise FilterError(
            f"campo no permitido: {', '.join(sorted(unknown))}; "
            f"los permitidos son: {', '.join(WHITELIST)}"
        )

    if "clarify" in raw:
        question = raw["clarify"]
        if not isinstance(question, str) or not question.strip():
            raise FilterError("clarify debe ser una pregunta")
        return {"clarify": question.strip()}

    vocab_index = _vocab_index(vocab)
    resolved: dict = {}
    for field in WHITELIST:
        if field == "clarify" or field not in raw:
            continue
        value = raw[field]
        if field in NUMERIC_FIELDS:
            resolved[field] = _number(field, value, vocab_index)
        elif field == "limit":
            limit = _integer(field, value, 1)
            if limit > 200:
                raise FilterError("limit debe ser ≤ 200")
            resolved[field] = limit
        elif field == "similar_to":
            resolved[field] = _integer(field, value, 1)
        elif field == "order_by":
            if value not in ORDER_BY_VALUES:
                raise FilterError(
                    f"order_by debe ser uno de {', '.join(ORDER_BY_VALUES)}"
                )
            resolved[field] = value
        elif field == "color":
            if value not in COLOR_VALUES:
                raise FilterError(
                    f"color debe ser uno de {', '.join(COLOR_VALUES)}"
                )
            resolved[field] = value
        elif field == "region":
            resolved[field] = _region(value)

    for family in ("ellipticity", "C", "A", "S"):
        low = resolved.get(f"{family}_min")
        high = resolved.get(f"{family}_max")
        if low is not None and high is not None and low > high:
            raise FilterError(f"{family}_min no puede superar a {family}_max")
    return resolved


def _fmt(value: float) -> str:
    return f"{value:g}".replace(".", ",")


def describe(filt: dict) -> str:
    """Deterministic Spanish sentence for the resolved filter."""
    order_by = filt.get("order_by", "score")
    limit = filt.get("limit")
    if order_by == "score":
        base = f"las {limit} más raras" if limit else "las más raras"
    else:
        base = f"los {limit} objetos" if limit else "los objetos"

    conditions: list[str] = []
    if "score_min" in filt:
        conditions.append(f"score ≥ {_fmt(filt['score_min'])}")
    for family in ("ellipticity", "C", "A", "S"):
        low = filt.get(f"{family}_min")
        high = filt.get(f"{family}_max")
        label = _LABELS[family]
        if low is not None and high is not None:
            conditions.append(f"{label} entre {_fmt(low)} y {_fmt(high)}")
        elif low is not None:
            conditions.append(f"{label} ≥ {_fmt(low)}")
        elif high is not None:
            conditions.append(f"{label} ≤ {_fmt(high)}")
    if "color" in filt:
        conditions.append(f"color {filt['color']}")
    if "region" in filt:
        x0, x1 = filt["region"]["x"]
        y0, y1 = filt["region"]["y"]
        conditions.append(
            f"en la región x [{_fmt(x0)}, {_fmt(x1)}] "
            f"y [{_fmt(y0)}, {_fmt(y1)}]"
        )
    if "similar_to" in filt:
        conditions.append(f"parecidos al objeto {filt['similar_to']}")

    if not conditions:
        return base
    return f"{base} con {', '.join(conditions)}"
