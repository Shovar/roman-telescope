"""Containment grouping: deblended fragments become children of their host.

Proximity is deliberately not used: two interacting galaxies can be close
without one living inside the other. Only a centroid inside the host ellipse
(counts as a fragment) is merged, so real pairs stay separate.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
from scipy.spatial import cKDTree


def _semi_axes(objects: pd.DataFrame, scale: float) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    n = len(objects)
    if "area" in objects:
        footprint = objects["area"].to_numpy(dtype=float)
    elif "npix" in objects:
        footprint = objects["npix"].to_numpy(dtype=float)
    else:
        footprint = np.ones(n)
    with np.errstate(invalid="ignore"):
        area_radius = np.sqrt(np.maximum(footprint, 1.0) / np.pi)
    kron = (
        objects["kron_radius"].to_numpy(dtype=float)
        if "kron_radius" in objects
        else np.full(n, np.nan)
    )
    kron = np.where(np.isfinite(kron) & (kron > 0), kron, 0.0)
    # SEP's Kron radius underestimates the extent of large objects, so the
    # footprint radius is a lower bound too.  Take the larger of the two.
    base = np.maximum(kron, area_radius)
    major = scale * base
    bad = ~np.isfinite(major) | (major <= 0)
    major[bad] = scale * np.sqrt(np.maximum(footprint[bad], 1.0) / np.pi)

    if {"a", "b"}.issubset(objects.columns):
        a = objects["a"].to_numpy(dtype=float)
        b = objects["b"].to_numpy(dtype=float)
        with np.errstate(divide="ignore", invalid="ignore"):
            ratio = np.where((a > 0) & (b > 0), b / a, 1.0)
        ratio = np.clip(ratio, 0.15, 1.0)
    else:
        ratio = np.ones(n)
    minor = major * ratio

    theta = (
        objects["theta"].to_numpy(dtype=float)
        if "theta" in objects
        else np.zeros(n)
    )
    theta = np.where(np.isfinite(theta), theta, 0.0)
    return major, minor, theta


def _inside(
    x: np.ndarray,
    y: np.ndarray,
    cx: float,
    cy: float,
    major: float,
    minor: float,
    theta: float,
) -> np.ndarray:
    dx = x - cx
    dy = y - cy
    cos_t = np.cos(theta)
    sin_t = np.sin(theta)
    u = dx * cos_t + dy * sin_t
    v = -dx * sin_t + dy * cos_t
    return (u / max(major, 1e-9)) ** 2 + (v / max(minor, 1e-9)) ** 2 <= 1.0


def containment_groups(objects: pd.DataFrame, scale: float = 2.5) -> pd.DataFrame:
    out = objects.copy()
    n = len(out)
    out["child_of"] = np.full(n, -1, dtype=np.int64)
    out["group_id"] = (
        out["oid"].to_numpy(dtype=np.int64)
        if "oid" in out
        else np.arange(n, dtype=np.int64)
    )
    out["group_size"] = np.ones(n, dtype=np.int32)
    if n == 0:
        return out

    x = out["x"].to_numpy(dtype=float)
    y = out["y"].to_numpy(dtype=float)
    npix = (
        out["npix"].to_numpy(dtype=float) if "npix" in out else np.ones(n, dtype=float)
    )
    major, minor, theta = _semi_axes(out, scale)

    order = np.argsort(-npix, kind="stable")
    tree = cKDTree(np.column_stack([x, y]))
    parent = np.full(n, -1, dtype=np.int64)

    for i in order:
        radius = float(major[i])
        if not np.isfinite(radius) or radius <= 0:
            continue
        candidates = tree.query_ball_point((x[i], y[i]), radius)
        for j in candidates:
            if j == i or parent[j] >= 0 or npix[j] >= npix[i]:
                continue
            if _inside(
                np.array([x[j]]),
                np.array([y[j]]),
                float(x[i]),
                float(y[i]),
                float(major[i]),
                float(minor[i]),
                float(theta[i]),
            )[0]:
                parent[j] = i

    oid = out["oid"].to_numpy(dtype=np.int64) if "oid" in out else np.arange(n)
    group_of = np.arange(n, dtype=np.int64)
    for i in range(n):
        root = i
        while parent[root] >= 0:
            root = int(parent[root])
        group_of[i] = root

    out["child_of"] = np.where(parent >= 0, oid[parent], -1).astype(np.int64)
    out["group_id"] = oid[group_of].astype(np.int64)
    sizes = pd.Series(out["group_id"]).value_counts()
    out["group_size"] = out["group_id"].map(sizes).astype(np.int32)
    return out


def add_group_scores(objects: pd.DataFrame) -> pd.DataFrame:
    """Rank a group by its best member and record which member that was."""
    out = objects.copy()
    if "group_id" not in out or len(out) == 0 or (out["group_id"] < 0).all():
        out["group_score"] = out["score"].astype(np.float32)
        out["group_best"] = out["oid"].astype(np.int64)
        return out

    best = (
        out.sort_values(["score", "oid"], ascending=[False, True])
        .drop_duplicates("group_id")
        .set_index("group_id")
    )
    out["group_score"] = out["group_id"].map(best["score"]).astype(np.float32)
    out["group_best"] = out["group_id"].map(best["oid"]).astype(np.int64)
    return out
