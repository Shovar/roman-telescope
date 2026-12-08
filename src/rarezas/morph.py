"""Classical morphology metrics: concentration, asymmetry, smoothness, color."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
import sep
import yaml
from PIL import Image
from scipy import ndimage

from .config import RunPaths
from .imageio import load_rgb
from .tables import read_objects


def concentration(flux_by_radius: np.ndarray) -> float:
    flux = np.asarray(flux_by_radius, dtype=float)
    flux = np.clip(flux, 0.0, None)
    total = flux.sum()
    if total <= 0:
        return 0.0
    cumulative = np.cumsum(flux) / total
    r20 = int(np.searchsorted(cumulative, 0.20)) + 1
    r80 = int(np.searchsorted(cumulative, 0.80)) + 1
    r20 = max(r20, 1)
    r80 = max(r80, r20)
    return float(5.0 * np.log10(r80 / r20))


def asymmetry(img: np.ndarray, mask: np.ndarray) -> float:
    img = np.asarray(img, dtype=float)
    mask = np.asarray(mask, dtype=bool)
    if img.size == 0:
        return 0.0
    rotated = img[::-1, ::-1]
    denominator = np.abs(img[mask]).sum()
    if denominator <= 0:
        return 0.0
    residual = np.abs(img - rotated)[mask].sum()
    return float(residual / denominator)


def smoothness(img: np.ndarray, mask: np.ndarray) -> float:
    img = np.asarray(img, dtype=float)
    mask = np.asarray(mask, dtype=bool)
    if img.size == 0:
        return 0.0
    smoothed = ndimage.uniform_filter(img, size=3, mode="nearest")
    denominator = np.abs(img[mask]).sum()
    if denominator <= 0:
        return 0.0
    residual = np.abs(img - smoothed)[mask].sum()
    return float(residual / denominator)


def _crop_from_config(run: RunPaths):
    if not run.config.exists():
        return None
    saved = yaml.safe_load(run.config.read_text()) or {}
    crop = saved.get("image", {}).get("crop")
    return tuple(crop) if crop else None


def _measure(patch_rgb: np.ndarray, cx: float, cy: float, cfg: dict):
    lum = (
        0.299 * patch_rgb[..., 0] + 0.587 * patch_rgb[..., 1] + 0.114 * patch_rgb[..., 2]
    ).astype(np.float32)
    height, width = lum.shape
    box = max(8, min(int(cfg["detect"]["background_box"]), width, height))
    bkg = sep.Background(lum, bw=box, bh=box, fw=3, fh=3)
    sub = lum - bkg
    rms = float(bkg.globalrms) or 1.0
    mask = sub > 1.5 * rms
    if mask.sum() < 5:
        mask = sub > 0

    yy, xx = np.mgrid[0:height, 0:width]
    radius = np.hypot(xx - cx, yy - cy)
    bins = int(radius.max()) + 1
    index = np.clip(radius.astype(int), 0, bins - 1)
    positive = np.clip(sub, 0.0, None) * mask
    flux_by_radius = np.bincount(index.ravel(), weights=positive.ravel(), minlength=bins)[:bins]

    c = concentration(flux_by_radius)
    a = min(2.0, max(0.0, asymmetry(sub, mask)))
    s = smoothness(sub, mask)

    rgb = patch_rgb.astype(np.float32)
    denom = rgb[..., 0] + rgb[..., 2]
    with np.errstate(divide="ignore", invalid="ignore"):
        color = np.where(denom > 0, (rgb[..., 0] - rgb[..., 2]) / denom, 0.0)
    weights = np.clip(sub, 0.0, None) * mask
    weight_sum = float(weights.sum())
    color_index = float((color * weights).sum() / weight_sum) if weight_sum > 0 else 0.0

    return c, a, s, color_index


def morph_all(image: Path, run: RunPaths, cfg: dict) -> pd.DataFrame:
    objects = read_objects(run)
    src = np.asarray(load_rgb(image, crop=_crop_from_config(run)), dtype=np.float32)
    height, width = src.shape[:2]

    rows = []
    margin = 8
    for row in objects.itertuples(index=False):
        x0 = max(0, int(row.x0) - margin)
        y0 = max(0, int(row.y0) - margin)
        x1 = min(width, int(row.x0) + int(row.size) + margin)
        y1 = min(height, int(row.y0) + int(row.size) + margin)
        if x1 <= x0 or y1 <= y0:
            rows.append((row.oid, 0.0, 0.0, 0.0, 0.0))
            continue
        patch = src[y0:y1, x0:x1]
        c, a, s, color = _measure(patch, float(row.x) - x0, float(row.y) - y0, cfg)
        rows.append((row.oid, c, a, s, color))

    return pd.DataFrame(rows, columns=["oid", "C", "A", "S", "color_index"])
