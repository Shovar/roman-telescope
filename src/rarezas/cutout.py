"""Object cutouts with asinh normalization."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import yaml
from PIL import Image

from .config import RunPaths
from .imageio import load_float
from .tables import read_objects


def footprint_radius(area: float | None) -> float:
    """Equivalent radius of the thresholded footprint."""
    if area is None or not np.isfinite(area) or area <= 0:
        return 0.0
    return float(np.sqrt(area / np.pi))


def extent_radius(kron_radius: float | None, area: float | None = None) -> float:
    """Conservative size estimate.

    SEP's ``kron_radius`` is a small quantile radius, not the object extent: on
    Fornax A the core has Kron 1.6 px against a footprint radius of 60 px. Using
    it alone crops extended structure, so take the largest available bound.
    """
    kron = kron_radius if kron_radius is not None else float("nan")
    if not np.isfinite(kron) or kron <= 0:
        kron = 0.0
    return max(float(kron), footprint_radius(area))


def cutout_side(kron_radius: float | None, cfg: dict, area: float | None = None) -> int:
    min_side = int(cfg["cutout"]["min_side"])
    side = int(np.ceil(cfg["cutout"]["kron_scale"] * extent_radius(kron_radius, area)))
    return max(min_side, side)


def _asinh(pixels: np.ndarray, a: float) -> np.ndarray:
    return np.arcsinh(pixels / a) / np.arcsinh(1.0 / a)


def _rgb_array(image) -> np.ndarray:
    """Native-precision (H, W, 3) float32; accepts arrays or PIL images."""
    if isinstance(image, np.ndarray):
        arr = image
    else:
        arr = np.asarray(image.convert("RGB"))
    return np.asarray(arr, dtype=np.float32)


def stretch_bounds(rgb: np.ndarray) -> tuple[float, float]:
    """One percentile stretch per image, shared by every cutout of the run.

    Normalising each cutout on its own gave a 6-count noise blob and a bright
    galaxy the same contrast, so the embedding could not see the brightness
    difference.  The bounds come from the whole frame instead.
    """
    arr = _rgb_array(rgb)
    lum = arr.mean(axis=2) if arr.ndim == 3 else arr
    lo, hi = np.percentile(lum, [0.5, 99.5])
    if not np.isfinite(lo) or not np.isfinite(hi) or hi <= lo:
        hi = lo + 1.0 if np.isfinite(lo) else 1.0
        lo = 0.0 if not np.isfinite(lo) else lo
    return float(lo), float(hi)


def make_cutout(
    image,
    x: float,
    y: float,
    side: int,
    cfg: dict,
    bounds: tuple[float, float] | None = None,
) -> Image.Image:
    """Crop a ``side`` box centered on (x, y), pad with black, resize to 96.

    ``image`` is either the native-precision frame (``load_float(...).rgb``)
    or a PIL image.  ``bounds`` is the shared ``(lo, hi)`` stretch; without it
    the box is stretched on its own, which is only right for a single image.
    """
    arr = _rgb_array(image)
    height, width = arr.shape[:2]
    half = side / 2.0
    x0 = int(round(x - half))
    y0 = int(round(y - half))
    canvas = np.zeros((side, side, 3), dtype=np.float32)
    sx0, sy0 = max(0, x0), max(0, y0)
    sx1, sy1 = min(width, x0 + side), min(height, y0 + side)
    if sx1 > sx0 and sy1 > sy0:
        canvas[sy0 - y0:sy1 - y0, sx0 - x0:sx1 - x0] = arr[sy0:sy1, sx0:sx1]

    lo, hi = bounds if bounds is not None else stretch_bounds(arr)
    norm = np.clip((canvas - lo) / (hi - lo), 0.0, 1.0)
    stretched = _asinh(norm, float(cfg["cutout"]["asinh_a"]))
    pixels = np.clip(stretched * 255.0, 0, 255).astype(np.uint8)
    out = Image.fromarray(pixels, mode="RGB")
    size = int(cfg["cutout"]["size"])
    if out.size != (size, size):
        out = out.resize((size, size), Image.LANCZOS)
    return out


def _crop_from_config(run: RunPaths):
    if not run.config.exists():
        return None
    saved = yaml.safe_load(run.config.read_text()) or {}
    crop = saved.get("image", {}).get("crop")
    return tuple(crop) if crop else None


def _group_boxes(objects) -> dict[int, tuple[float, float, int]]:
    """Union bounding box per group: (centre x, centre y, side)."""
    if "group_id" not in objects.columns or "x0" not in objects.columns:
        return {}
    boxes: dict[int, tuple[float, float, int]] = {}
    valid = objects[objects["group_id"] >= 0]
    for group_id, group in valid.groupby("group_id"):
        x0 = float(group["x0"].min())
        y0 = float(group["y0"].min())
        x1 = float((group["x0"] + group["size"]).max())
        y1 = float((group["y0"] + group["size"]).max())
        side = int(np.ceil(max(x1 - x0, y1 - y0) * 1.1)) + 8
        boxes[int(group_id)] = ((x0 + x1) / 2.0, (y0 + y1) / 2.0, side)
    return boxes


def cutout_all(image: Path, run: RunPaths, cfg: dict) -> None:
    objects = read_objects(run)
    # Native precision, not the 8-bit display copy: quantising before the
    # stretch threw away the faint end that separates a noise blob from a
    # low-surface-brightness galaxy.
    src = load_float(image, crop=_crop_from_config(run)).rgb
    bounds = stretch_bounds(src)
    run.cutouts.mkdir(parents=True, exist_ok=True)
    boxes = _group_boxes(objects)

    for row in objects.itertuples(index=False):
        group_id = int(getattr(row, "group_id", -1))
        child_of = int(getattr(row, "child_of", -1))
        group_size = int(getattr(row, "group_size", 0))
        side = cutout_side(getattr(row, "kron_radius", None), cfg, area=float(row.area))
        img = make_cutout(src, float(row.x), float(row.y), side, cfg, bounds)
        img.save(run.cutouts / f"{int(row.oid)}.png")
        # The embedding must describe the object itself, so it always uses the
        # individual cutout.  A separate union-bbox image is written only for
        # the report, where a fragment group is shown as one entry.
        if child_of == -1 and group_size > 1 and group_id in boxes:
            cx, cy, gside = boxes[group_id]
            make_cutout(src, cx, cy, gside, cfg, bounds).save(
                run.cutouts / f"group_{int(row.oid)}.png"
            )
