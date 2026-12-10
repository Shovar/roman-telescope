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
        f"{name} (número o «vocab:palabra»)", minimum, maximum
    )


FILTER_SCHEMA: dict = {
    "type": "object",
    "properties": {
        "feature": {
            "type": "string",
            "enum": list(FEATURES),
            "description": "Característica Zoobot; ordena por su probabilidad conjunta. "
            + "; ".join(f"{key} = {value}" for key, value in FEATURES.items()),
        },
        "feature_min": _range_schema("feature_min"),
        "order_by": {
            "type": "string",
            "enum": [value for value in ORDER_BY_VALUES if value != "interest"],
            "description": "Columna de ordenación descendente.",
        },
        "limit": {
            "type": "integer",
            "minimum": 1,
            "maximum": 200,
            "description": "Número de objetos a devolver.",
        },
        "forma": {
            "type": "string",
            "enum": list(FORMA_VALUES),
            "description": "Forma medida sobre la imagen, no una clase morfológica.",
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
                "Tono dominante: rojo, azul o blanco (sin tinte rojo ni azul)."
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
                "Fracciones del ancho y alto; x=0 izquierda, y=0 arriba. "
                "La esquina inferior derecha es x [0.5, 1], y [0.5, 1]."
            ),
        },
        "similar_to": {
            "type": "integer",
            "minimum": 1,
            "description": (
                "oid del objeto de referencia. Ordena por distancia coseno "
                "ascendente; combine con max_distance para limitar el radio."
            ),
        },
        "max_distance": {
            "type": "number",
            "minimum": 0,
            "maximum": 2,
            "description": (
                "Distancia coseno máxima (0 = idéntico, 2 = opuesto) cuando se "
                "usa similar_to."
            ),
        },
        "clarify": {
            "type": "string",
            "minLength": 1,
            "description": (
                "Pregunta al usuario, sola y sin otros campos, solo cuando la "
                "consulta no menciona forma, color, zona, número ni referencia."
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
    "p_star": "probabilidad de estrella",
    "ellipticity": "elipticidad",
    "C": "C",
    "A": "A",
    "S": "S",
    "area": "área",
    "size": "tamaño",
    "flux": "flujo",
    "saturation_frac": "fracción saturada",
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


def _preset(
    field: str, value, allowed: tuple[str, ...], index: dict[str, dict]
) -> dict[str, float]:
    """Expand a named preset such as ``forma: alargada`` into numeric bounds."""
    if not isinstance(value, str):
        raise FilterError(f"{field} debe ser un texto")
    word = canon_word(value)
    if word not in allowed:
        raise FilterError(f"{field} debe ser uno de {', '.join(allowed)}")
    entry = index.get(word)
    if entry is None:
        raise FilterError(f"la palabra «{value}» no existe en el vocabulario")
    fields: dict[str, float] = {}
    for name, number in entry.items():
        if name in NUMERIC_FIELDS:
            fields[name] = _number(name, number, index)
    if not fields:
        raise FilterError(f"la palabra «{value}» no define ninguna medida")
    return fields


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
        elif field == "feature":
            if not isinstance(value, str) or value not in FEATURES:
                raise FilterError("característica Zoobot desconocida")
            resolved[field] = value
        elif field == "color":
            if not isinstance(value, str) or canon_word(value) not in COLOR_ALIASES:
                raise FilterError(
                    f"color debe ser uno de {', '.join(COLOR_VALUES)}"
                )
            resolved[field] = COLOR_ALIASES[canon_word(value)]
        elif field == "region":
            resolved[field] = _region(value)

    # similar_to defines its own order; a model-added order_by would reorder
    # the result by score and hide the nearest neighbours.
    if "similar_to" in resolved:
        resolved.pop("order_by", None)
    elif "max_distance" in resolved:
        raise FilterError("max_distance solo tiene sentido con similar_to")
    if "feature_min" in resolved and "feature" not in resolved:
        raise FilterError("feature_min requiere feature")
    if "feature" in resolved and resolved.get("order_by", "score") != "score":
        raise FilterError("una característica Zoobot exige ordenar por su probabilidad")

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
            raise FilterError(f"{family}_min no puede superar a {family}_max")
    return resolved


def _fmt(value: float) -> str:
    return f"{value:g}".replace(".", ",")


def describe(filt: dict) -> str:
    """Deterministic Spanish sentence for the resolved filter."""
    order_by = filt.get("order_by", "score")
    limit = filt.get("limit")
    target = filt.get("similar_to")
    if target is not None:
        base = f"los {limit} objetos más parecidos" if limit else "los objetos más parecidos"
        base += f" al objeto {target}"
    elif "feature" in filt:
        base = f"los {limit} objetos" if limit else "los objetos"
        base += f" ordenados por {FEATURES[filt['feature']]}"
    elif order_by == "score":
        base = f"los {limit} objetos con mayor confianza principal" if limit else "los objetos con mayor confianza principal"
    else:
        qualifier = {
            "area": "más grandes",
            "size": "más grandes",
            "flux": "más brillantes",
            "ellipticity": "más alargadas",
            "interest": "más interesantes",
        }.get(order_by, f"ordenados por {_LABELS.get(order_by, order_by)}")
        base = f"los {limit} {qualifier}" if limit else f"los {qualifier}"

    conditions: list[str] = []
    if "feature_min" in filt:
        conditions.append(f"probabilidad conjunta ≥ {_fmt(filt['feature_min'])}")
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
            conditions.append(f"{label} entre {_fmt(low)} y {_fmt(high)}")
        elif low is not None:
            conditions.append(f"{label} ≥ {_fmt(low)}")
        elif high is not None:
            conditions.append(f"{label} ≤ {_fmt(high)}")
    if "max_distance" in filt:
        conditions.append(f"distancia ≤ {_fmt(filt['max_distance'])}")
    if "color" in filt:
        conditions.append(f"color {filt['color']}")
    if "region" in filt:
        x0, x1 = filt["region"]["x"]
        y0, y1 = filt["region"]["y"]
        conditions.append(
            f"en la región x [{_fmt(x0)}, {_fmt(x1)}] "
            f"y [{_fmt(y0)}, {_fmt(y1)}]"
        )

    if not conditions:
        return base
    return f"{base} con {', '.join(conditions)}"
