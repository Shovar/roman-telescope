"""Image loading and normalization.

Detection runs on native-precision luminance (uint16 TIFF and FITS included),
not on an 8-bit copy: quantizing a 16-bit frame or a float exposure throws away
the dynamic range and clips the diffraction spikes into the FWHM.  Display
paths still get an 8-bit stretch, but only when they explicitly ask for one.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import numpy as np
from PIL import Image

# Roman full-frame JPEGs are ~12k x 8k (95 MP); keep a ceiling above that.
Image.MAX_IMAGE_PIXELS = 150_000_000

_WIDTH16_MODES = {"I;16", "I;16B", "I;16L", "I;16N"}
_FITS_SUFFIXES = {".fits", ".fit", ".fts", ".fz", ".fits.gz", ".fit.gz"}
# Only these integer ceilings mean "clipped at the dtype maximum"; a 32-bit
# integer or a float exposure has no meaningful saturation level.
_SATURATION_CEILINGS = {np.dtype("uint8"): 255.0, np.dtype("uint16"): 65535.0}


@dataclass(frozen=True)
class LoadedImage:
    """Native-precision RGB data plus the dtype ceiling, if it has one."""

    rgb: np.ndarray  # float32, (H, W, 3), native units
    ceiling: float | None
    dtype: str

    @property
    def size(self) -> tuple[int, int]:
        return int(self.rgb.shape[1]), int(self.rgb.shape[0])


def is_fits(path: Path) -> bool:
    name = str(path).lower()
    return any(name.endswith(suffix) for suffix in _FITS_SUFFIXES)


def _crop_array(arr: np.ndarray, crop) -> np.ndarray:
    if crop is None:
        return arr
    x0, y0, w, h = crop
    return arr[y0:y0 + h, x0:x0 + w]


def _as_rgb(arr: np.ndarray) -> np.ndarray:
    """Force (H, W, 3) float32, replacing non-finite values with zero."""
    data = np.asarray(arr).astype(np.float32, copy=False)
    data = np.nan_to_num(data, nan=0.0, posinf=0.0, neginf=0.0)
    if data.ndim == 2:
        data = np.repeat(data[..., None], 3, axis=2)
    elif data.ndim == 3:
        if data.shape[0] == 3 and data.shape[2] != 3:
            data = np.moveaxis(data, 0, -1)  # FITS RGB is (3, H, W)
        if data.shape[2] == 1:
            data = np.repeat(data, 3, axis=2)
        elif data.shape[2] > 3:
            data = data[..., :3]
    else:
        raise ValueError(f"no se puede interpretar un array de forma {data.shape}")
    return np.ascontiguousarray(data, dtype=np.float32)


def _load_fits(path: Path) -> tuple[np.ndarray, np.dtype]:
    try:
        from astropy.io import fits
    except ImportError as exc:  # pragma: no cover - declared dependency
        raise RuntimeError("para leer FITS instala astropy (uv add astropy)") from exc
    with fits.open(path, memmap=False) as hdul:
        data = None
        for hdu in hdul:
            if getattr(hdu, "data", None) is not None:
                data = np.asarray(hdu.data)
                break
        if data is None:
            raise ValueError(f"{path} no contiene datos en ninguna extensión")
    return data, np.dtype(data.dtype)


def _load_pil(path: Path, crop) -> tuple[np.ndarray, float | None, np.dtype]:
    with Image.open(path) as img:
        if crop is not None:
            x0, y0, w, h = crop
            img = img.crop((x0, y0, x0 + w, y0 + h))
        if img.mode in {"P", "CMYK", "YCbCr", "HSV"}:
            img = img.convert("RGB")
        elif img.mode in {"RGBA", "LA", "PA"}:
            rgba = img.convert("RGBA")
            background = Image.new("RGB", img.size, (0, 0, 0))
            background.paste(rgba, mask=rgba.split()[-1])
            img = background
        arr = np.asarray(img)
        dtype = np.dtype(arr.dtype)
        # 16-bit TIFFs report ``I;16``; ``I`` (int32) and ``F`` (float) carry
        # no reliable ceiling, so saturation detection stays disabled there.
        ceiling = _SATURATION_CEILINGS.get(dtype)
        return arr, ceiling, dtype


def load_float(path: Path, crop: tuple[int, int, int, int] | None = None) -> LoadedImage:
    """Load an image at native precision for detection and measurement."""
    path = Path(path)
    if is_fits(path):
        data, dtype = _load_fits(path)
        data = _crop_array(data, crop)
        ceiling = _SATURATION_CEILINGS.get(dtype)
        return LoadedImage(_as_rgb(data), ceiling, dtype.name)
    arr, ceiling, dtype = _load_pil(path, crop)
    return LoadedImage(_as_rgb(arr), ceiling, dtype.name)


def nodata_mask(rgb: np.ndarray) -> np.ndarray:
    """Pixels without exposure: exactly at the frame's floor value.

    Mosaics pad the frame with pure black; a background fitted across that
    step produces full-tile stripes and fake sources.  Only the exact floor
    is masked: the sky sits a few counts above it, so a robust threshold
    would eat real low-surface-brightness pixels.
    """
    data = np.asarray(rgb, dtype=np.float32)
    values = data.max(axis=2) if data.ndim == 3 else data
    floor = float(np.nanmin(values))
    top = float(np.nanmax(values))
    if not np.isfinite(floor) or not np.isfinite(top) or top <= floor:
        return np.zeros(values.shape, dtype=bool)
    tolerance = max(1e-6, (top - floor) * 1e-9)
    return values <= floor + tolerance


def to_display_image(rgb: np.ndarray) -> Image.Image:
    """8-bit stretch of native data, for previews and the app."""
    rgb = _as_rgb(rgb)
    lum = (
        0.299 * rgb[..., 0] + 0.587 * rgb[..., 1] + 0.114 * rgb[..., 2]
    ).astype(np.float32)
    finite = lum[np.isfinite(lum)]
    if finite.size:
        lo, hi = np.percentile(finite, [0.5, 99.5])
    else:
        lo, hi = 0.0, 1.0
    if not np.isfinite(lo) or not np.isfinite(hi) or hi <= lo:
        hi = lo + 1.0 if np.isfinite(lo) else 1.0
        lo = 0.0 if not np.isfinite(lo) else lo
    scaled = np.clip((rgb - lo) / (hi - lo), 0.0, 1.0) * 255.0
    return Image.fromarray(scaled.astype(np.uint8), mode="RGB")


def load_rgb(path: Path, crop: tuple[int, int, int, int] | None = None) -> Image.Image:
    """8-bit display image, stretched from the native data.

    Detection must not use this (it would reintroduce the quantization); it is
    for previews, cutouts and the app.
    """
    return to_display_image(load_float(path, crop).rgb)


def image_size(path: Path) -> tuple[int, int]:
    """(width, height) without decoding the pixels when the header has them."""
    path = Path(path)
    if is_fits(path):
        try:
            from astropy.io import fits

            with fits.open(path, memmap=True) as hdul:
                for hdu in hdul:
                    if getattr(hdu, "data", None) is None:
                        continue
                    data = hdu.data
                    if data.ndim == 3 and data.shape[0] == 3:
                        return int(data.shape[2]), int(data.shape[1])
                    return int(data.shape[-1]), int(data.shape[-2])
        except ImportError:  # pragma: no cover - declared dependency
            pass
    with Image.open(path) as img:
        return int(img.size[0]), int(img.size[1])
