"""Ingest: tile grid, manifest and preview."""

from __future__ import annotations

from dataclasses import asdict, dataclass
from pathlib import Path

import numpy as np
from PIL import Image

import yaml

from .config import RunPaths, sha256_file  # noqa: F401  (re-exported per interface)
from .imageio import is_fits, load_float, to_display_image
from .tables import write_parquet

import pandas as pd


@dataclass(frozen=True)
class Tile:
    tile_id: int
    x0: int
    y0: int
    w: int
    h: int


def _starts(length: int, size: int, step: int) -> list[int]:
    if length <= size:
        return [0]
    starts = list(range(0, length - size + 1, step))
    if starts[-1] + size < length:
        starts.append(length - size)
    return starts


def tile_grid(width: int, height: int, size: int, overlap: int) -> list[Tile]:
    if size <= 0:
        raise ValueError("tile size must be positive")
    if overlap >= size:
        raise ValueError("overlap must be smaller than size")
    step = size - overlap
    xs = _starts(width, size, step)
    ys = _starts(height, size, step)
    tiles: list[Tile] = []
    tile_id = 0
    for y0 in ys:
        for x0 in xs:
            w = min(size, width - x0)
            h = min(size, height - y0)
            tiles.append(Tile(tile_id=tile_id, x0=x0, y0=y0, w=w, h=h))
            tile_id += 1
    return tiles


def make_preview(image: Image.Image, max_side: int = 1600) -> Image.Image:
    arr = np.asarray(image.convert("RGB")).astype(np.float32)
    lum = arr.mean(axis=2)
    lo, hi = np.percentile(lum, [0.5, 99.5])
    if hi <= lo:
        hi = lo + 1.0
    stretched = np.clip((arr - lo) / (hi - lo), 0, 1) * 255.0
    preview = Image.fromarray(stretched.astype(np.uint8), mode="RGB")
    preview.thumbnail((max_side, max_side))
    return preview


def _tiff_wcs(img: Image.Image) -> dict | None:
    tags = getattr(img, "tag_v2", None)
    if tags is None:
        return None
    scale = tags.get(33550)
    origin = tags.get(33922)
    if not scale or not origin:
        return None
    return {"pixel_scale": [float(v) for v in scale], "origin": [float(v) for v in origin]}


def ingest(
    image: Path,
    run: RunPaths,
    cfg: dict,
    crop: tuple[int, int, int, int] | None = None,
) -> list[Tile]:
    image = Path(image)
    wcs = None
    if not is_fits(image):
        with Image.open(image) as raw:
            wcs = _tiff_wcs(raw)

    loaded = load_float(image, crop)
    width, height = loaded.size
    rgb = to_display_image(loaded.rgb)

    tiles = tile_grid(width, height, cfg["tile"]["size"], cfg["tile"]["overlap"])
    write_parquet(
        pd.DataFrame([asdict(t) for t in tiles]),
        run.tiles,
    )

    preview = make_preview(rgb, cfg.get("preview", {}).get("max_side", 1600))
    preview.save(run.preview)

    saved = yaml.safe_load(run.config.read_text()) if run.config.exists() else {}
    saved.setdefault("image", {})
    saved["image"].update(
        {
            "width": width,
            "height": height,
            "crop": list(crop) if crop is not None else None,
            "wcs": wcs,
            "dtype": loaded.dtype,
            "ceiling": loaded.ceiling,
            "sha256": sha256_file(image),
        }
    )
    run.config.write_text(yaml.safe_dump(saved, sort_keys=False, allow_unicode=True))
    return tiles
