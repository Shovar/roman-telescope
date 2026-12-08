"""Global filtering: cross-tile dedupe, star/border/saturation cuts and cap."""

from __future__ import annotations

import numpy as np
import pandas as pd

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

    cells: dict[tuple[int, int], list[int]] = {}
    for i in range(n):
        key = (int(np.floor(x[i] / radius)), int(np.floor(y[i] / radius)))
        cells.setdefault(key, []).append(i)

    r2 = radius * radius
    for (cx, cy), members in cells.items():
        for dx in (-1, 0, 1):
            for dy in (-1, 0, 1):
                others = cells.get((cx + dx, cy + dy))
                if not others:
                    continue
                for i in members:
                    for j in others:
                        if i >= j:
                            continue
                        if (x[i] - x[j]) ** 2 + (y[i] - y[j]) ** 2 <= r2:
                            _union(parent, i, j)

    clusters: dict[int, list[int]] = {}
    for i in range(n):
        clusters.setdefault(_find(parent, i), []).append(i)

    npix = dets["npix"].to_numpy() if "npix" in dets else np.zeros(n)
    flags = (
        dets["flags"].to_numpy(dtype=np.int32)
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
