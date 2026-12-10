"""Source detection per tile with SEP.

Two passes run per tile: the nominal one on the background-subtracted frame,
and a optional low-surface-brightness pass on a Gaussian-smoothed copy with a
higher threshold.  The second pass recovers diffuse objects that the nominal
threshold fragments, while the smoothing keeps its noise false positives down.
Both passes use SEP's local RMS map (``bkg.rms()``) instead of a single global
value, because the noise varies across the tile and around bright objects.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
import sep
from scipy import ndimage

from .imageio import load_float, nodata_mask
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


def saturation_level(cfg: dict, ceiling: float | None) -> float | None:
    """Absolute clipping level in native units, or ``None`` if unknown.

    ``filter.saturation_value`` overrides everything (useful for FITS, where
    the header may declare a real saturation level).  Otherwise the level is a
    fraction of the integer dtype ceiling: 0.98 * 255 = 250 for 8-bit data.
    """
    fc = cfg["filter"]
    explicit = fc.get("saturation_value")
    if explicit is not None:
        return float(explicit)
    if ceiling is None:
        return None
    return float(fc.get("saturation_frac", 0.98)) * float(ceiling)


def _empty() -> pd.DataFrame:
    return pd.DataFrame({c: pd.Series(dtype="float64") for c in COLUMNS})


def _noise_map(bkg: sep.Background, region: np.ndarray) -> np.ndarray:
    rms = np.ascontiguousarray(bkg.rms(), dtype=np.float32)
    if rms.shape != region.shape:
        return np.full(region.shape, float(bkg.globalrms) or 1.0, dtype=np.float32)
    floor = max(float(bkg.globalrms) * 1e-3, 1e-6)
    return np.maximum(rms, floor)


def _extract(
    sub: np.ndarray,
    err,
    threshold: float,
    minarea: int,
    deblend_cont: float,
    mask: np.ndarray | None = None,
):
    return sep.extract(
        sub,
        thresh=threshold,
        err=err,
        minarea=int(minarea),
        deblend_cont=float(deblend_cont),
        mask=mask,
        segmentation_map=True,
    )


def _frame(objects, segmap: np.ndarray, sub: np.ndarray, saturated: np.ndarray, tile: Tile):
    if len(objects) == 0:
        return _empty()
    n = len(objects)
    seg = segmap.ravel()
    counts = np.bincount(seg, minlength=n + 1)
    clipped = np.bincount(
        seg, weights=saturated.ravel().astype(np.float32), minlength=n + 1
    )
    sat_frac = clipped[1:n + 1] / np.maximum(counts[1:n + 1], 1)

    seg_ids = np.arange(1, n + 1)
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


def _duplicates_of_sharp(diffuse, sharp) -> np.ndarray:
    """Diffuse detections whose centre falls inside a nominal detection."""
    if diffuse is None or sharp is None or len(diffuse) == 0 or len(sharp) == 0:
        return np.zeros(len(diffuse) if diffuse is not None else 0, dtype=bool)
    cx = diffuse["x"][:, None]
    cy = diffuse["y"][:, None]
    x0 = sharp["xmin"][None, :]
    x1 = sharp["xmax"][None, :]
    y0 = sharp["ymin"][None, :]
    y1 = sharp["ymax"][None, :]
    inside = (cx >= x0) & (cx <= x1) & (cy >= y0) & (cy <= y1)
    return inside.any(axis=1)


def _valid(
    objects, mask: np.ndarray | None, tile: Tile, cfg: dict
) -> np.ndarray:
    """Objects centred on masked pixels or spanning a whole tile are noise."""
    keep = np.ones(len(objects), dtype=bool)
    if len(objects) == 0:
        return keep
    if mask is not None:
        cx = np.clip(np.rint(objects["x"]).astype(int), 0, mask.shape[1] - 1)
        cy = np.clip(np.rint(objects["y"]).astype(int), 0, mask.shape[0] - 1)
        keep &= ~mask[cy, cx]
    span = float(cfg["detect"].get("reject_tile_span", 0.8))
    if span > 0:
        width = objects["xmax"] - objects["xmin"] + 1
        height = objects["ymax"] - objects["ymin"] + 1
        fills = (width >= span * tile.w) | (height >= span * tile.h)
        # Filling the tile is only suspicious when the detection also runs
        # into its border: that is the shape of a background fit breaking at an
        # exposure edge.  A large galaxy centred in the tile has the same
        # footprint but stops short of the edges, and used to be deleted here.
        # Its copies in neighbouring tiles still touch a border; dedupe keeps
        # the centred one.
        touches = (
            (objects["xmin"] <= 0)
            | (objects["ymin"] <= 0)
            | (objects["xmax"] >= tile.w - 1)
            | (objects["ymax"] >= tile.h - 1)
        )
        keep &= ~(fills & touches)
    return keep


def _keep_objects(objects, segmap: np.ndarray, keep: np.ndarray):
    """Subset a SEP catalogue and renumber its segmentation labels."""
    if keep.all():
        return objects, segmap
    return objects[keep], _remap_segmentation(segmap, objects, keep)


def detect_tile(
    lum: np.ndarray,
    tile: Tile,
    cfg: dict,
    ceiling: float | None = None,
    nodata: np.ndarray | None = None,
) -> pd.DataFrame:
    dc = cfg["detect"]
    region = np.ascontiguousarray(lum[tile.y0:tile.y0 + tile.h, tile.x0:tile.x0 + tile.w])
    if region.size == 0:
        return _empty()
    mask = None
    if nodata is not None:
        candidate = nodata[tile.y0:tile.y0 + tile.h, tile.x0:tile.x0 + tile.w]
        if candidate.shape == region.shape and candidate.any():
            mask = ndimage.binary_dilation(
                candidate, iterations=max(0, int(dc.get("nodata_dilate", 4)))
            )
            exposed = region[~mask]
            if exposed.size == 0:
                return _empty()
            # SEP has no mask-aware background: fill the no-data area with the
            # sky level so the fit does not see a huge step at the edge.
            region = np.where(mask, float(np.median(exposed)), region)
    bkg = sep.Background(
        region,
        bw=dc["background_box"],
        bh=dc["background_box"],
        fw=dc.get("background_filter", 3),
        fh=dc.get("background_filter", 3),
    )
    sub = region - bkg
    err = _noise_map(bkg, region)
    deblend = float(dc.get("deblend_cont", 0.005))
    level = saturation_level(cfg, ceiling)
    saturated = region >= level if level is not None else np.zeros(region.shape, dtype=bool)

    objects, segmap = _extract(
        sub, err, float(dc["threshold_sigma"]), int(dc["minarea"]), deblend,
        mask=mask,
    )
    if len(objects):
        objects, segmap = _keep_objects(objects, segmap, _valid(objects, mask, tile, cfg))
    frames = []
    sharp = objects if len(objects) else None
    if len(objects):
        frames.append(_frame(objects, segmap, sub, saturated, tile))

    diffuse_cfg = dc.get("diffuse") or {}
    if diffuse_cfg.get("enabled", False) and float(diffuse_cfg.get("sigma", 0.0)) > 0:
        sigma = float(diffuse_cfg["sigma"])
        smooth = ndimage.gaussian_filter(sub, sigma=sigma, mode="nearest")
        # Smoothing averages down the noise: propagate the RMS map instead of
        # comparing the smoothed pixels against the unsmoothed sigma.
        err_smooth = np.sqrt(
            ndimage.gaussian_filter(err * err, sigma=sigma, mode="nearest")
        )
        smooth_objects, smooth_seg = _extract(
            smooth,
            np.ascontiguousarray(err_smooth, dtype=np.float32),
            float(diffuse_cfg.get("threshold_sigma", 4.0)),
            int(diffuse_cfg.get("minarea", dc["minarea"])),
            deblend,
            mask=mask,
        )
        if len(smooth_objects):
            keep = _valid(smooth_objects, mask, tile, cfg)
            keep &= ~_duplicates_of_sharp(smooth_objects, sharp)
            if keep.any():
                frames.append(
                    _frame(
                        smooth_objects[keep],
                        _remap_segmentation(smooth_seg, smooth_objects, keep),
                        smooth,
                        saturated,
                        tile,
                    )
                )

    if not frames:
        return _empty()
    return pd.concat(frames, ignore_index=True)


def _remap_segmentation(segmap: np.ndarray, objects, keep: np.ndarray) -> np.ndarray:
    """Renumber the kept labels to 1..N so bincount and kron see a dense map."""
    lookup = np.zeros(len(objects) + 1, dtype=np.int32)
    lookup[1:][keep] = np.arange(1, int(keep.sum()) + 1, dtype=np.int32)
    return lookup[segmap]


def detect_all(
    image: Path,
    tiles: list[Tile],
    cfg: dict,
    crop: tuple[int, int, int, int] | None = None,
) -> pd.DataFrame:
    loaded = load_float(image, crop=crop)
    lum = luminance(loaded.rgb)
    nodata = nodata_mask(loaded.rgb)
    frames = []
    for tile in tiles:
        df = detect_tile(lum, tile, cfg, ceiling=loaded.ceiling, nodata=nodata)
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
