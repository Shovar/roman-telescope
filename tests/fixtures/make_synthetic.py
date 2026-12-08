"""Deterministic synthetic Roman-like scene with injected rarities.

The scene is built in signal-to-noise units (background noise sigma = 1) and
converted to 8-bit RGB with a fixed gain, so object contrasts in the ground
truth are meaningful.
"""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path

import numpy as np
from PIL import Image
from scipy.special import gammaincinv

GAIN = 3.0
OFFSET = 20.0
NOISE_SIGMA = 1.0

COLOR_TINT = {"rojo": (1.6, 1.0, 0.75), "azul": (0.75, 1.0, 1.6)}


@dataclass(frozen=True)
class InjectedObject:
    kind: str
    x: float
    y: float
    radius: float
    contrast: float
    color: str


@dataclass
class SyntheticScene:
    image: Image.Image
    objects: list[InjectedObject]
    width: int
    height: int
    n_background: int


def _bn(n: float) -> float:
    return float(gammaincinv(2.0 * n, 0.5))


def _bounds(cx: float, cy: float, rmax: float, width: int, height: int):
    x0 = max(0, int(cx - rmax))
    x1 = min(width, int(cx + rmax) + 1)
    y0 = max(0, int(cy - rmax))
    y1 = min(height, int(cy + rmax) + 1)
    return x0, y0, x1, y1


def _add_profile(canvas: np.ndarray, prof: np.ndarray, x0: int, y0: int, tint) -> None:
    if prof.size == 0:
        return
    h, w = canvas.shape[:2]
    y1 = min(h, y0 + prof.shape[0])
    x1 = min(w, x0 + prof.shape[1])
    block = prof[: y1 - y0, : x1 - x0]
    canvas[y0:y1, x0:x1] += block[..., None] * np.asarray(tint, dtype=np.float32)


def _add_sersic(
    canvas, cx, cy, re, n, amp, ell, theta, tint, rmax=None
) -> None:
    height, width = canvas.shape[:2]
    rmax = rmax if rmax is not None else max(6.0, 7.0 * re)
    x0, y0, x1, y1 = _bounds(cx, cy, rmax, width, height)
    if x1 <= x0 or y1 <= y0:
        return
    yy, xx = np.mgrid[y0:y1, x0:x1]
    dx = xx - cx
    dy = yy - cy
    ct, st = np.cos(theta), np.sin(theta)
    xr = dx * ct + dy * st
    yr = -dx * st + dy * ct
    q = max(0.15, 1.0 - ell)
    r = np.sqrt((xr / re) ** 2 + (yr / (re * q)) ** 2)
    with np.errstate(over="ignore", invalid="ignore", divide="ignore"):
        prof = np.exp(-_bn(n) * (r ** (1.0 / n) - 1.0))
    prof = np.nan_to_num(prof, nan=0.0, posinf=0.0)
    prof[r > rmax / re] = 0.0
    prof *= amp / max(float(prof.max()), 1e-9)
    _add_profile(canvas, prof, x0, y0, tint)


def _add_gaussian(canvas, cx, cy, sigma, amp, tint) -> None:
    height, width = canvas.shape[:2]
    rmax = 5.0 * sigma
    x0, y0, x1, y1 = _bounds(cx, cy, rmax, width, height)
    if x1 <= x0 or y1 <= y0:
        return
    yy, xx = np.mgrid[y0:y1, x0:x1]
    prof = amp * np.exp(-((xx - cx) ** 2 + (yy - cy) ** 2) / (2.0 * sigma**2))
    _add_profile(canvas, prof, x0, y0, tint)


def _add_ring(canvas, cx, cy, radius, width, amp, tint, theta=None) -> None:
    height, w_img = canvas.shape[:2]
    rmax = radius + 4.0 * width
    x0, y0, x1, y1 = _bounds(cx, cy, rmax, w_img, height)
    if x1 <= x0 or y1 <= y0:
        return
    yy, xx = np.mgrid[y0:y1, x0:x1]
    dx = xx - cx
    dy = yy - cy
    r = np.hypot(dx, dy)
    prof = amp * np.exp(-0.5 * ((r - radius) / width) ** 2)
    if theta is not None:
        angle = np.arctan2(dy, dx)
        lo, hi = theta
        prof[(angle < lo) | (angle > hi)] = 0.0
    _add_profile(canvas, prof, x0, y0, tint)


def _add_spiral(canvas, cx, cy, re, amp, ell, theta, tint) -> None:
    _add_sersic(canvas, cx, cy, re, 1.0, amp * 0.6, ell, theta, tint)
    arms = 60
    t = np.linspace(0.05, 1.0, arms)
    for sign in (-1.0, 1.0):
        rr = re * (0.4 + 2.2 * t)
        ang = theta + sign * (3.0 * t + 0.4)
        px = cx + rr * np.cos(ang)
        py = cy + rr * np.sin(ang)
        for x, y, k in zip(px, py, t):
            _add_gaussian(canvas, x, y, sigma=max(1.0, re * 0.22), amp=amp * (0.5 - 0.3 * k), tint=tint)


def _injected_specs(width: int, height: int):
    return [
        ("ring", 0.171 * width, 0.30 * height, 22.0, {"radius": 22.0, "width": 4.5}),
        ("merger", 0.50 * width, 0.507 * height, 26.0, {"re": 14.0}),
        ("arc", 0.32 * width, 0.70 * height, 32.0, {"radius": 28.0, "width": 5.0}),
        ("tail", 0.80 * width, 0.233 * height, 34.0, {}),
        ("ring", 0.60 * width, 0.833 * height, 20.0, {"radius": 18.0, "width": 3.5}),
        ("merger", 0.167 * width, 0.767 * height, 20.0, {"re": 10.0}),
        ("arc", 0.833 * width, 0.633 * height, 28.0, {"radius": 24.0, "width": 4.0}),
        ("compact", 0.40 * width, 0.233 * height, 14.0, {"re": 6.0}),
    ]


def _draw_injected(canvas, kind, cx, cy, radius, amp, tint, rng, extra, idx) -> None:
    if kind == "ring":
        _add_ring(canvas, cx, cy, extra["radius"], extra["width"], amp, tint)
    elif kind == "arc":
        lo = -2.4 + 0.3 * idx
        hi = lo + 1.3
        _add_ring(canvas, cx, cy, extra["radius"], extra["width"], amp, tint, theta=(lo, hi))
    elif kind == "merger":
        sep = 0.9 * extra["re"]
        _add_sersic(canvas, cx - sep, cy, extra["re"], 1.4, amp, 0.35, 0.6, tint)
        _add_sersic(canvas, cx + sep, cy + 0.4 * sep, extra["re"] * 0.8, 2.2, amp * 0.8, 0.3, -0.5, tint)
        _add_gaussian(canvas, cx, cy + 0.2 * sep, sigma=extra["re"] * 0.45, amp=amp * 0.25, tint=tint)
    elif kind == "tail":
        for k in np.linspace(0.0, 1.0, 18):
            _add_gaussian(
                canvas,
                cx - 1.6 * radius * k,
                cy + 0.9 * radius * np.sin(2.5 * k) * k,
                sigma=3.0 + 2.0 * k,
                amp=amp * (1.0 - 0.6 * k),
                tint=tint,
            )
    elif kind == "compact":
        # A small edge-on disk, not a PSF: an exponential (n=1) elliptical profile
        # has flux/peak well above 1.3*fwhm^2, so the star filter keeps it.
        _add_sersic(canvas, cx, cy, extra["re"], 1.0, amp, 0.6, 0.8, tint)


def make_scene(seed: int = 42, width: int = 3000, height: int = 3000) -> SyntheticScene:
    rng = np.random.default_rng(seed)
    canvas = np.zeros((height, width, 3), dtype=np.float32)

    n_background = 400
    for i in range(n_background):
        cx = float(rng.uniform(20, width - 20))
        cy = float(rng.uniform(20, height - 20))
        tint = COLOR_TINT["azul" if rng.random() < 0.5 else "rojo"]
        if rng.random() < 0.4:
            fwhm = float(rng.uniform(2.2, 2.8))
            _add_gaussian(canvas, cx, cy, fwhm / 2.3548, float(rng.uniform(5, 60)), tint)
        else:
            re = float(np.exp(rng.uniform(np.log(1.5), np.log(12.0))))
            n = float(rng.uniform(0.5, 4.0))
            amp = float(rng.uniform(3, 40))
            ell = float(rng.uniform(0.0, 0.7))
            theta = float(rng.uniform(0, np.pi))
            if rng.random() < 0.25 and re > 3:
                _add_spiral(canvas, cx, cy, re, amp, ell, theta, tint)
            else:
                _add_sersic(canvas, cx, cy, re, n, amp, ell, theta, tint)

    injected: list[InjectedObject] = []
    for idx, (kind, cx, cy, radius, extra) in enumerate(_injected_specs(width, height)):
        contrast = float(rng.uniform(4.5, 7.5))
        color = "rojo" if idx % 2 == 0 else "azul"
        _draw_injected(canvas, kind, cx, cy, radius, contrast, COLOR_TINT[color], rng, extra, idx)
        injected.append(
            InjectedObject(
                kind=kind,
                x=float(cx),
                y=float(cy),
                radius=float(radius),
                contrast=contrast,
                color=color,
            )
        )

    canvas += rng.normal(0.0, NOISE_SIGMA, canvas.shape).astype(np.float32)
    pixels = np.clip(OFFSET + GAIN * canvas, 0, 255).astype(np.uint8)
    image = Image.fromarray(pixels, mode="RGB")
    return SyntheticScene(
        image=image,
        objects=injected,
        width=width,
        height=height,
        n_background=n_background,
    )


def save_scene(scene: SyntheticScene, out_dir: Path) -> tuple[Path, Path]:
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    png = out_dir / "synthetic.png"
    meta = out_dir / "synthetic.json"
    scene.image.save(png)
    meta.write_text(
        json.dumps(
            {
                "width": scene.width,
                "height": scene.height,
                "n_background": scene.n_background,
                "objects": [o.__dict__ for o in scene.objects],
            },
            indent=2,
        )
    )
    return png, meta
