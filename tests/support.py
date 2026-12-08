"""Shared test doubles."""

from __future__ import annotations

from hashlib import sha256

import numpy as np
from PIL import Image

EMBED_DIM = 384


class FakeEmbedder:
    """Deterministic stand-in for Embedder, keyed by image content."""

    def __init__(self, dim: int = EMBED_DIM):
        self.dim = dim
        self.model_name = "fake-dinov2"
        self.calls = 0

    def encode_batch(self, images: list[Image.Image]) -> np.ndarray:
        self.calls += 1
        rows = []
        for img in images:
            digest = sha256(img.convert("RGB").tobytes()).digest()
            seed = int.from_bytes(digest[:8], "little")
            rng = np.random.default_rng(seed)
            vec = rng.normal(size=self.dim).astype(np.float32)
            vec /= np.linalg.norm(vec)
            rows.append(vec)
        return np.stack(rows)

    def close(self) -> None:  # pragma: no cover - parity with Embedder
        pass


def nearest_objects(objs, injected):
    """Detected row nearest to each injected object (one per injected)."""
    out = []
    for inj in injected:
        d2 = (objs["x"] - inj.x) ** 2 + (objs["y"] - inj.y) ** 2
        out.append(objs.loc[d2.idxmin()])
    return out


def make_objects(n: int, seed: int = 0):
    """Plausible object table with oids 0..n-1 for scoring tests."""
    import pandas as pd

    rng = np.random.default_rng(seed)
    return pd.DataFrame(
        {
            "oid": np.arange(n, dtype=np.int64),
            "x": rng.uniform(0, 3000, n),
            "y": rng.uniform(0, 3000, n),
            "npix": rng.integers(20, 400, n),
            "C": rng.normal(1.2, 0.3, n),
            "A": rng.normal(0.4, 0.2, n),
            "S": rng.normal(0.3, 0.1, n),
            "ellipticity": rng.uniform(0.0, 0.8, n),
        }
    )
