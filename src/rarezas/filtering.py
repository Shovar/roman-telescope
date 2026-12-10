"""Global filtering: cross-tile dedupe, star/border/saturation cuts and cap."""

from __future__ import annotations

import numpy as np
import pandas as pd
from scipy.spatial import cKDTree

FLAG_BORDER = 1
FLAG_SATURATED = 2
FLAG_MERGED = 4


def _find(parent: list[int], i: int) -> int:
    while parent[i] != i:
        parent[i] = parent[parent[i]]
        i = parent[i]
    return i


def _union(parent: list[int], a: int, b: int) -> None:
    ra, rb = _find(parent, a), _find(parent, b)
    if ra != rb:
        parent[rb] = ra


def dedupe(dets: pd.DataFrame, radius: float) -> pd.DataFrame:
    """Merge detections closer than ``radius`` px, keeping the largest npix.

    Test the object that crosses a tile boundary is seen twice; with 64 px of
    overlap the merged representative carries the union flag (bit 4).
    """
    if dets.empty:
        out = dets.copy()
        out["flags"] = pd.Series(dtype="int32")
        return out

    x = dets["x"].to_numpy(dtype=float)
    y = dets["y"].to_numpy(dtype=float)
    n = len(dets)
    parent = list(range(n))

    # A ball query in a KD-tree replaces the hand-rolled 3x3 cell sweep; the
    # radius is the same, so the merge behaviour is unchanged.
    tree = cKDTree(np.column_stack([x, y]))
    for i, j in tree.query_pairs(radius, output_type="ndarray"):
        _union(parent, int(i), int(j))

    clusters: dict[int, list[int]] = {}
    for i in range(n):
        clusters.setdefault(_find(parent, i), []).append(i)

    npix = dets["npix"].to_numpy() if "npix" in dets else np.zeros(n)
    flags = (
        dets["flags"].to_numpy(dtype=np.int32).copy()
        if "flags" in dets
        else np.zeros(n, dtype=np.int32)
    )

    chosen: list[int] = []
    for members in clusters.values():
        rep = min(members, key=lambda i: (-npix[i], y[i], x[i]))
        if len(members) > 1:
            flags[rep] |= FLAG_MERGED
        chosen.append(rep)

    out = dets.iloc[sorted(chosen)].copy().reset_index(drop=True)
    out["flags"] = flags[sorted(chosen)].astype(np.int32)
    return out


def _psf_fwhm(dets: pd.DataFrame) -> pd.Series:
    """Per-tile PSF estimate shrunk towards the global median.

    A hard ``counts >= 20`` switch made the cut jump when a tile lost one
    object.  Shrinkage moves continuously: a tile with 50 objects keeps its own
    median, a tile with 3 is pulled back to the global one.
    """
    if dets.empty:
        return pd.Series(dtype="float64")
    global_psf = float(dets["fwhm"].median())
    per_tile = dets.groupby("tile_id")["fwhm"].transform("median")
    counts = dets.groupby("tile_id")["fwhm"].transform("size").to_numpy(dtype=float)
    prior = 20.0
    shrunk = (counts * per_tile.to_numpy(dtype=float) + prior * global_psf) / (counts + prior)
    return pd.Series(shrunk, index=dets.index)


def apply_filters(dets: pd.DataFrame, width: int, height: int, cfg: dict) -> pd.DataFrame:
    """Drop PSF-like stars, border streaks and nearly all-clipped cores.

    Survivors keep flags: 1 = close to the image border, 2 = saturated (the
    cutout keeps the object; a bright nucleus in a stretched press JPEG hits
    255 and used to be thrown away), 4 = merged from several tiles.  Only the
    ``saturation_drop`` fraction (default 1.0, i.e. never) discards a clipped
    object.
    """
    fc = cfg["filter"]
    if dets.empty:
        out = dets.copy()
        out["flags"] = pd.Series(dtype="int32")
        out["saturation_frac"] = pd.Series(dtype="float32")
        return out

    out = dets.copy()
    if "flags" not in out:
        out["flags"] = 0
    out["flags"] = out["flags"].astype(np.int32)
    if "saturation_frac" not in out:
        out["saturation_frac"] = 0.0
    out["saturation_frac"] = out["saturation_frac"].fillna(0.0).astype(float)

    psf = _psf_fwhm(out)
    with np.errstate(divide="ignore", invalid="ignore"):
        flux_peak = out["flux"].to_numpy(dtype=float) / out["peak"].to_numpy(dtype=float)
    is_star = (
        out["fwhm"].to_numpy(dtype=float) < fc["star_fwhm_ratio"] * psf.to_numpy(dtype=float)
    ) & (flux_peak < fc["star_flux_peak_factor"] * out["fwhm"].to_numpy(dtype=float) ** 2)

    edge_dist = np.minimum(
        np.minimum(out["x"].to_numpy(float), out["y"].to_numpy(float)),
        np.minimum(width - out["x"].to_numpy(float), height - out["y"].to_numpy(float)),
    )

    too_close = edge_dist < fc["border_px"]
    flag_border = (edge_dist >= fc["border_px"]) & (edge_dist < fc["flag_border_px"])
    clipped = out["saturation_frac"].to_numpy() > fc["saturation_drop"]
    flag_sat = out["saturation_frac"].to_numpy() >= fc["saturation_flag"]

    out.loc[flag_border, "flags"] |= FLAG_BORDER
    out.loc[flag_sat, "flags"] |= FLAG_SATURATED

    # Diffraction spikes and reflections are thin, very elongated detections.
    # Rejecting them by geometry keeps the ranking from filling with rays.
    if {"a", "b"}.issubset(out.columns):
        with np.errstate(divide="ignore", invalid="ignore"):
            ratio = out["a"].to_numpy(float) / np.maximum(out["b"].to_numpy(float), 0.1)
        streak = (
            (out["a"].to_numpy(float) >= fc["streak_a_min"])
            & (out["b"].to_numpy(float) <= fc["streak_b_max"])
            & (ratio >= fc["streak_ratio"])
        )
    else:
        streak = np.zeros(len(out), dtype=bool)

    keep = ~(is_star | too_close | clipped | streak)
    out = out[keep]
    if len(out) > fc["max_objects"]:
        out = _cap(out, int(fc["max_objects"]))
    return out.reset_index(drop=True)


def _cap(dets: pd.DataFrame, limit: int) -> pd.DataFrame:
    """Keep the brightest *and* the largest, not just the brightest.

    A flux-only cap dropped extended galaxies on crowded frames: 20 000 star
    wings fit in, while big low-surface-brightness objects did not.  Ranking by
    the best of both percentiles keeps either kind of stand-out object.
    """
    flux_rank = dets["flux"].rank(pct=True, method="first")
    area = dets["area"] if "area" in dets else dets["npix"]
    area_rank = area.rank(pct=True, method="first")
    quality = np.maximum(flux_rank, area_rank)
    order = quality.sort_values(ascending=False).index[:limit]
    return dets.loc[order]


def assign_oids(dets: pd.DataFrame) -> pd.DataFrame:
    """Assign oids by on-sky position: round to 0.1 px, sort by (y, x)."""
    out = dets.copy()
    key = pd.DataFrame({"ry": out["y"].round(1), "rx": out["x"].round(1)})
    order = key.sort_values(["ry", "rx"], kind="mergesort").index
    out = out.loc[order].reset_index(drop=True)
    out["oid"] = np.arange(len(out), dtype=np.int64)
    columns = ["oid"] + [c for c in out.columns if c != "oid"]
    return out[columns]
