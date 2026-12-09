"""Image loading and normalization."""

from __future__ import annotations

from pathlib import Path

import numpy as np
from PIL import Image

# Roman full-frame JPEGs are ~12k x 8k (95 MP); keep a ceiling above that.
Image.MAX_IMAGE_PIXELS = 150_000_000

_WIDTH16_MODES = {"I;16", "I;16B", "I;16L", "I;16N"}


def _to_rgb8(img: Image.Image) -> Image.Image:
    if img.mode in _WIDTH16_MODES:
        data = np.asarray(img).astype(np.float32) / 257.0
        data = np.clip(data, 0, 255).astype(np.uint8)
        return Image.fromarray(data, mode="L").convert("RGB")
    if img.mode == "I" or img.mode == "F":
        data = np.asarray(img).astype(np.float32)
        finite = data[np.isfinite(data)]
        if finite.size:
            lo, hi = np.percentile(finite, [0.5, 99.5])
            if hi <= lo:
                hi = lo + 1.0
            data = (data - lo) / (hi - lo)
        else:
            data = np.zeros_like(data)
        data = np.clip(data * 255.0, 0, 255).astype(np.uint8)
        return Image.fromarray(data, mode="L").convert("RGB")
    if img.mode in {"RGBA", "LA", "PA"}:
        background = Image.new("RGB", img.size, (0, 0, 0))
        alpha = img.convert("RGBA")
        background.paste(alpha, mask=alpha.split()[-1])
        return background
    return img.convert("RGB")


def load_rgb(path: Path, crop: tuple[int, int, int, int] | None = None) -> Image.Image:
    """Open an image, optionally crop (x0, y0, w, h), and normalize to 8-bit RGB."""
    with Image.open(Path(path)) as img:
        if crop is not None:
            x0, y0, w, h = crop
            img = img.crop((x0, y0, x0 + w, y0 + h))
        return _to_rgb8(img.copy())
