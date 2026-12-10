"""Rarity score: LOF + IsolationForest on embeddings, morphology as a bonus."""

from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.decomposition import PCA
from sklearn.ensemble import IsolationForest
from sklearn.neighbors import LocalOutlierFactor, NearestNeighbors

MORPH_COLUMNS = ("C", "A", "S", "ellipticity")


def robust_z(values: np.ndarray) -> np.ndarray:
    arr = np.asarray(values, dtype=float)
    median = np.median(arr)
    mad = np.median(np.abs(arr - median))
    scale = max(1.4826 * mad, 1e-6)
    return (arr - median) / scale


def capped_scale(values: np.ndarray, cap: float = 5.0, absolute: bool = False) -> np.ndarray:
    """Robust z-score mapped to [0, 1] with a hard cap.

    Rank normalisation made every outlier equally extreme; a 6-sigma object and
    a 12-sigma one both ended at 1.0.  Keeping the z magnitude until ``cap``
    preserves that difference while stopping one pathological object from
    dominating the weighted sum.
    """
    z = np.asarray(robust_z(values), dtype=float)
    if absolute:
        z = np.abs(z)
    else:
        z = np.clip(z, 0.0, None)
    return np.clip(z, 0.0, float(cap)) / float(cap)


def _lof_scores(x: np.ndarray, k: int) -> np.ndarray:
    n = len(x)
    if n < 3:
        return np.zeros(n)
    k = max(1, min(k, n - 1))
    lof = LocalOutlierFactor(n_neighbors=k, metric="cosine", novelty=False)
    lof.fit(x)
    return -lof.negative_outlier_factor_


def _iso_scores(x: np.ndarray, cfg: dict) -> np.ndarray:
    n = len(x)
    if n < 3:
        return np.zeros(n)
    components = max(1, min(int(cfg["score"]["pca_dims"]), n - 1, x.shape[1]))
    seed = int(cfg["score"]["iforest_seed"])
    reduced = PCA(n_components=components, random_state=seed).fit_transform(x)
    forest = IsolationForest(
        n_estimators=int(cfg["score"]["iforest_estimators"]),
        random_state=seed,
        n_jobs=1,
    )
    forest.fit(reduced)
    return -forest.score_samples(reduced)


def _morph_scores(objects: pd.DataFrame, cap: float) -> np.ndarray:
    n = len(objects)
    if n == 0:
        return np.zeros(0)
    stacked = []
    for column in MORPH_COLUMNS:
        if column in objects:
            stacked.append(
                capped_scale(objects[column].to_numpy(dtype=float), cap, absolute=True)
            )
    if not stacked:
        return np.zeros(n)
    return np.max(np.vstack(stacked), axis=0)


def _percentile(values: np.ndarray) -> np.ndarray:
    return pd.Series(np.asarray(values, dtype=float)).rank(pct=True).to_numpy(dtype=float)


def interest_scores(objects: pd.DataFrame, cfg: dict) -> np.ndarray:
    """Heuristic "worth looking at" score from measured features.

    Large, coloured and structured objects rank above small, colourless,
    circular detections, and likely stars are demoted.  This is an ordering
    heuristic for visual review, not a morphology classifier: it does not
    distinguish a spiral from an elliptical or detect lens arcs.
    """
    n = len(objects)
    if n == 0:
        return np.zeros(0, dtype=np.float32)
    ic = cfg["score"].get("interest", {})
    extent_source = objects["npix"] if "npix" in objects else objects["area"]
    extent = _percentile(np.log1p(extent_source.fillna(0).to_numpy(dtype=float)))
    if "color_index" in objects:
        color = _percentile(objects["color_index"].abs().fillna(0).to_numpy(dtype=float))
    else:
        color = np.full(n, 0.5)
    if {"A", "ellipticity"}.issubset(objects.columns):
        structure = _percentile(
            objects["A"].fillna(0).clip(lower=0).to_numpy(dtype=float)
            + objects["ellipticity"].fillna(0).clip(lower=0).to_numpy(dtype=float)
        )
    else:
        structure = np.full(n, 0.5)
    if "group_size" in objects:
        group = _percentile(np.log1p(objects["group_size"].fillna(1).to_numpy(dtype=float)))
    else:
        group = np.zeros(n)
    p_star = (
        objects["p_star"].fillna(0).clip(0, 1).to_numpy(dtype=float)
        if "p_star" in objects
        else np.zeros(n)
    )
    base = (
        float(ic.get("extent", 0.45)) * extent
        + float(ic.get("color", 0.25)) * color
        + float(ic.get("structure", 0.15)) * structure
        + float(ic.get("group", 0.15)) * group
    )
    penalty = float(ic.get("star_penalty", 0.5))
    return np.clip(base * (1.0 - penalty * p_star), 0.0, 1.0).astype(np.float32)


def attach_interest(objects: pd.DataFrame, cfg: dict) -> pd.DataFrame:
    """Add the visual-interest ordering score (needs p_star/group columns)."""
    out = objects.copy()
    out["interest"] = interest_scores(out, cfg)
    return out


def _neighbors(x: np.ndarray, oids: np.ndarray, count: int):
    n = len(x)
    lists, dists = [], []
    if n <= 1:
        return [[] for _ in range(n)], [[] for _ in range(n)]
    k = min(count + 1, n)
    nn = NearestNeighbors(n_neighbors=k, metric="cosine")
    nn.fit(x)
    distances, indices = nn.kneighbors(x)
    for i in range(n):
        row_idx, row_dist = [], []
        for j, d in zip(indices[i], distances[i]):
            if int(j) == i:
                continue
            row_idx.append(int(oids[j]))
            row_dist.append(float(d))
            if len(row_idx) == count:
                break
        lists.append(row_idx)
        dists.append(row_dist)
    return lists, dists


def score_all(objects: pd.DataFrame, embeddings: np.ndarray, cfg: dict) -> pd.DataFrame:
    x = np.asarray(embeddings, dtype=float)
    n = len(objects)
    out = objects.copy()
    if n == 0:
        for col in ("s_lof", "s_iso", "s_morph", "score"):
            out[col] = pd.Series(dtype="float64")
        out["neighbors"] = pd.Series(dtype="object")
        out["neighbor_dist"] = pd.Series(dtype="object")
        return out

    sc = cfg["score"]
    cap = float(sc.get("z_cap", 5.0))
    lof_raw = _lof_scores(x, int(sc["lof_k"]))
    iso_raw = _iso_scores(x, cfg)
    morph_raw = _morph_scores(out, cap)

    out["s_lof"] = capped_scale(lof_raw, cap)
    out["s_iso"] = capped_scale(iso_raw, cap)
    out["s_morph"] = morph_raw

    weights = sc["weights"]
    out["score"] = (
        float(weights["lof"]) * out["s_lof"]
        + float(weights["iso"]) * out["s_iso"]
        + float(weights["morph"]) * out["s_morph"]
    )

    oids = out["oid"].to_numpy()
    neigh, dist = _neighbors(x, oids, int(sc["neighbors"]))
    out["neighbors"] = neigh
    out["neighbor_dist"] = [np.asarray(d, dtype=np.float32) for d in dist]
    return out
