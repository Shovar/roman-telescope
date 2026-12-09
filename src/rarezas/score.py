"""Rarity score: LOF + IsolationForest on embeddings, morphology as a bonus."""

from __future__ import annotations

import numpy as np
import pandas as pd
from scipy.stats import rankdata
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


def rank_normalize(values: np.ndarray) -> np.ndarray:
    arr = np.asarray(values, dtype=float)
    n = arr.size
    if n == 0:
        return arr
    if n == 1:
        return np.zeros(1, dtype=float)
    ranks = rankdata(arr, method="average")
    return (ranks - 1.0) / (n - 1.0)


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
    reduced = PCA(n_components=components, random_state=42).fit_transform(x)
    forest = IsolationForest(
        n_estimators=int(cfg["score"]["iforest_estimators"]),
        random_state=int(cfg["score"]["iforest_seed"]),
        n_jobs=1,
    )
    forest.fit(reduced)
    return -forest.score_samples(reduced)


def _morph_scores(objects: pd.DataFrame) -> np.ndarray:
    n = len(objects)
    if n == 0:
        return np.zeros(0)
    stacked = []
    for column in MORPH_COLUMNS:
        if column in objects:
            stacked.append(np.abs(robust_z(objects[column].to_numpy(dtype=float))))
    if not stacked:
        return np.zeros(n)
    return np.max(np.vstack(stacked), axis=0)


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
    lof_raw = _lof_scores(x, int(sc["lof_k"]))
    iso_raw = _iso_scores(x, cfg)
    morph_raw = _morph_scores(out)

    out["s_lof"] = rank_normalize(lof_raw)
    out["s_iso"] = rank_normalize(iso_raw)
    out["s_morph"] = rank_normalize(morph_raw)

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
