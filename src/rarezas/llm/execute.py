"""Whitelisted execution of a validated filter over an object table."""

from __future__ import annotations

import numpy as np
import pandas as pd

from .base import FilterError

_COLUMNS = {
    "score_min": "score",
    "p_star_min": "p_star",
    "p_star_max": "p_star",
    "ellipticity_min": "ellipticity",
    "ellipticity_max": "ellipticity",
    "C_min": "C",
    "C_max": "C",
    "A_min": "A",
    "A_max": "A",
    "S_min": "S",
    "S_max": "S",
    "area_min": "area",
    "area_max": "area",
    "size_min": "size",
    "size_max": "size",
    "flux_min": "flux",
    "flux_max": "flux",
    "saturation_frac_min": "saturation_frac",
    "saturation_frac_max": "saturation_frac",
}

_ORDER_COLUMNS = ("score", "interest", "ellipticity", "area", "flux", "size")

# Cosine distances only need the direction: normalise once per embedding
# matrix instead of recomputing every norm on every query.
_UNIT_CACHE: dict[tuple, tuple[np.ndarray, np.ndarray]] = {}


def _unit_vectors(embeddings: np.ndarray) -> np.ndarray:
    vectors = np.asarray(embeddings, dtype=np.float32)
    key = (vectors.__array_interface__["data"][0], vectors.shape, vectors.dtype.str)
    cached = _UNIT_CACHE.get(key)
    if cached is not None and cached[0] is vectors:
        return cached[1]
    norms = np.linalg.norm(vectors, axis=1, keepdims=True)
    units = (vectors / np.maximum(norms, 1e-12)).astype(np.float32, copy=False)
    if len(_UNIT_CACHE) >= 2:
        _UNIT_CACHE.clear()
    _UNIT_CACHE[key] = (vectors, units)
    return units


def _cosine_distances(embeddings: np.ndarray, target: int) -> np.ndarray:
    units = _unit_vectors(embeddings)
    distance = 1.0 - units @ units[target]
    return np.clip(distance, 0.0, 2.0)


def execute(
    filt: dict,
    objects: pd.DataFrame,
    embeddings: np.ndarray,
    cfg: dict,
) -> pd.DataFrame:
    """Apply ``filt`` using literal column names only (never eval/query)."""
    frame = objects.reset_index(drop=True).copy()
    mask = np.ones(len(frame), dtype=bool)

    feature = filt.get("feature")
    if feature is not None:
        if "similar_to" not in filt and filt.get("order_by", "score") != "score":
            raise FilterError("una característica Zoobot exige ordenar por su probabilidad")
        if feature not in frame.columns:
            raise FilterError(f"esta ejecución no tiene la característica {feature}")
        mask &= frame[feature].to_numpy() >= float(filt.get("feature_min", 0))

    for field, column in _COLUMNS.items():
        if field not in filt:
            continue
        if column not in frame.columns:
            raise FilterError(f"objects no tiene la columna {column}")
        if column == "p_star" and frame[column].isna().all():
            raise FilterError(
                "esta ejecución no tiene p_star; configura star.reference y reejecuta"
            )
        value = filt[field]
        if field.endswith("_min"):
            mask &= frame[column].to_numpy() >= value
        else:
            mask &= frame[column].to_numpy() <= value

    if "color" in filt:
        if "color_index" not in frame.columns:
            raise FilterError("objects no tiene la columna color_index")
        threshold = float(cfg.get("color", {}).get("threshold", 0.05))
        colors = np.where(
            frame["color_index"].to_numpy() > threshold,
            "rojo",
            np.where(frame["color_index"].to_numpy() < -threshold, "azul", "blanco"),
        )
        mask &= colors == filt["color"]

    if "region" in filt:
        image = cfg.get("image", {})
        if "width" not in image or "height" not in image:
            raise FilterError("la configuración no tiene image.width/image.height")
        x0, x1 = filt["region"]["x"]
        y0, y1 = filt["region"]["y"]
        width, height = float(image["width"]), float(image["height"])
        mask &= (frame["x"].to_numpy() >= x0 * width) & (
            frame["x"].to_numpy() <= x1 * width
        )
        mask &= (frame["y"].to_numpy() >= y0 * height) & (
            frame["y"].to_numpy() <= y1 * height
        )

    if "similar_to" in filt:
        similar_to = int(filt["similar_to"])
        if embeddings is None or len(embeddings) != len(frame):
            raise FilterError("los embeddings no están alineados con los objetos")
        positions = np.flatnonzero(frame["oid"].to_numpy() == similar_to)
        if positions.size == 0:
            raise FilterError(f"no existe el objeto {similar_to}")
        target = int(positions[0])
        frame["distance"] = _cosine_distances(embeddings, target)
        mask &= frame["oid"].to_numpy() != similar_to
        if "max_distance" in filt:
            mask &= frame["distance"].to_numpy() <= float(filt["max_distance"])

    if "similar_to" in filt:
        # Nearest first: a redundant order_by must not reorder by score.
        frame = frame[mask].sort_values(
            ["distance", "oid"], ascending=[True, True], kind="mergesort"
        )
    elif feature is not None:
        frame = frame[mask].sort_values(
            [feature, "oid"], ascending=[False, True], kind="mergesort"
        )
    elif "order_by" in filt:
        order_by = filt["order_by"]
        if order_by not in _ORDER_COLUMNS:
            raise FilterError(f"order_by no permitido: {order_by}")
        if order_by not in frame.columns:
            raise FilterError(
                f"esta ejecución no tiene {order_by}; reejecuta el pipeline"
            )
        if order_by == "interest" and frame[order_by].isna().all():
            raise FilterError("esta ejecución no calcula puntuación de interés")
        frame = frame[mask].sort_values(
            [order_by, "oid"], ascending=[False, True], kind="mergesort"
        )
    else:
        frame = frame[mask].sort_values("oid", kind="mergesort")

    if "limit" in filt:
        frame = frame.head(int(filt["limit"]))
    return frame.reset_index(drop=True)
