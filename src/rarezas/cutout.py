"""Object cutouts with asinh normalization."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import yaml
from PIL import Image

from .config import RunPaths
from .imageio import load_rgb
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


def make_cutout(image: Image.Image, x: float, y: float, side: int, cfg: dict) -> Image.Image:
    """Crop a ``side`` box centered on (x, y), pad with black, resize to 96."""
    half = side / 2.0
    x0 = int(round(x - half))
    y0 = int(round(y - half))
    canvas = Image.new("RGB", (side, side), (0, 0, 0))
    src = image.convert("RGB")
    box = (max(0, x0), max(0, y0), min(src.width, x0 + side), min(src.height, y0 + side))
    if box[2] > box[0] and box[3] > box[1]:
        patch = src.crop(box)
        canvas.paste(patch, (box[0] - x0, box[1] - y0))

    arr = np.asarray(canvas, dtype=np.float32)
    lum = arr.mean(axis=2)
    lo, hi = np.percentile(lum, [0.5, 99.5])
    if not np.isfinite(lo) or not np.isfinite(hi) or hi <= lo:
        hi = lo + 1.0 if np.isfinite(lo) else 1.0
        lo = 0.0 if not np.isfinite(lo) else lo
    norm = np.clip((arr - lo) / (hi - lo), 0.0, 1.0)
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
    src = load_rgb(image, crop=_crop_from_config(run))
    run.cutouts.mkdir(parents=True, exist_ok=True)
    boxes = _group_boxes(objects)

    for row in objects.itertuples(index=False):
        group_id = int(getattr(row, "group_id", -1))
        child_of = int(getattr(row, "child_of", -1))
        group_size = int(getattr(row, "group_size", 0))
        side = cutout_side(getattr(row, "kron_radius", None), cfg, area=float(row.area))
        img = make_cutout(src, float(row.x), float(row.y), side, cfg)
        img.save(run.cutouts / f"{int(row.oid)}.png")
        # The embedding must describe the object itself, so it always uses the
        # individual cutout.  A separate union-bbox image is written only for
        # the report, where a fragment group is shown as one entry.
        if child_of == -1 and group_size > 1 and group_id in boxes:
            cx, cy, gside = boxes[group_id]
            make_cutout(src, cx, cy, gside, cfg).save(
                run.cutouts / f"group_{int(row.oid)}.png"
            )
