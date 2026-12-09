"""Source detection per tile with SEP."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
import sep

from .imageio import load_rgb
from .ingest import Tile

COLUMNS = [
    "x", "y", "flux", "peak", "npix", "a", "b", "theta", "fwhm",
    "kron_radius", "saturation_frac", "x0", "y0", "size", "tile_id",
]


def luminance(rgb: np.ndarray) -> np.ndarray:
    arr = np.asarray(rgb, dtype=np.float32)
    if arr.ndim == 2:
        return arr
    return (0.299 * arr[..., 0] + 0.587 * arr[..., 1] + 0.114 * arr[..., 2]).astype(np.float32)


def _empty() -> pd.DataFrame:
    return pd.DataFrame({c: pd.Series(dtype="float64") for c in COLUMNS})


def detect_tile(lum: np.ndarray, tile: Tile, cfg: dict) -> pd.DataFrame:
    dc = cfg["detect"]
    region = np.ascontiguousarray(lum[tile.y0:tile.y0 + tile.h, tile.x0:tile.x0 + tile.w])
    if region.size == 0:
        return _empty()
    bkg = sep.Background(
        region,
        bw=dc["background_box"],
        bh=dc["background_box"],
        fw=dc.get("background_filter", 3),
        fh=dc.get("background_filter", 3),
    )
    sub = region - bkg
    objects, segmap = sep.extract(
        sub,
        thresh=float(dc["threshold_sigma"]),
        err=float(bkg.globalrms),
        minarea=int(dc["minarea"]),
        segmentation_map=True,
    )
    if len(objects) == 0:
        return _empty()
    saturated = region >= float(cfg["filter"]["saturation_value"])
    sat_frac = np.array(
        [float(saturated[segmap == i + 1].mean()) for i in range(len(objects))],
        dtype=float,
    )
    seg_ids = np.arange(1, len(objects) + 1)
    kron = sep.kron_radius(
        sub,
        objects["x"],
        objects["y"],
        objects["a"],
        objects["b"],
        objects["theta"],
        6.0,
        seg_id=seg_ids,
        segmap=segmap,
    )[0]
    df = pd.DataFrame(
        {
            "x": objects["x"].astype(float),
            "y": objects["y"].astype(float),
            "flux": objects["flux"].astype(float),
            "peak": objects["peak"].astype(float),
            "npix": objects["npix"].astype(int),
            "a": objects["a"].astype(float),
            "b": objects["b"].astype(float),
            "theta": objects["theta"].astype(float),
            "kron_radius": np.asarray(kron, dtype=float),
            "saturation_frac": sat_frac,
        }
    )
    df["fwhm"] = 2.3548 * np.sqrt(df["a"] * df["b"])
    df["x0"] = objects["xmin"].astype(float)
    df["y0"] = objects["ymin"].astype(float)
    df["size"] = np.maximum(
        objects["xmax"] - objects["xmin"], objects["ymax"] - objects["ymin"]
    ).astype(float) + 1.0
    df["tile_id"] = tile.tile_id
    return df[COLUMNS]


def detect_all(
    image: Path,
    tiles: list[Tile],
    cfg: dict,
    crop: tuple[int, int, int, int] | None = None,
) -> pd.DataFrame:
    rgb = np.asarray(load_rgb(image, crop=crop), dtype=np.uint8)
    lum = luminance(rgb)
    frames = []
    for tile in tiles:
        df = detect_tile(lum, tile, cfg)
        if df.empty:
            continue
        df["x"] = df["x"] + tile.x0
        df["y"] = df["y"] + tile.y0
        df["x0"] = df["x0"] + tile.x0
        df["y0"] = df["y0"] + tile.y0
        frames.append(df)
    if not frames:
        return _empty()
    return pd.concat(frames, ignore_index=True)
