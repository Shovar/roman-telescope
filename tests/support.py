"""Shared test doubles."""

from __future__ import annotations

from hashlib import sha256
from pathlib import Path

import numpy as np
import yaml
from PIL import Image

EMBED_DIM = 384

VOCAB: dict = yaml.safe_load(
    (Path(__file__).parent.parent / "config" / "vocab.yaml").read_text()
)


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


class FakeProvider:
    """Scripted LLMProvider: hands back responses in order and counts calls."""

    name = "fake"
    model = "fake-model"

    def __init__(self, responses: list[str | dict], delay_s: float = 0.0):
        self.responses = list(responses)
        self.delay_s = delay_s
        self.calls = 0

    def _next(self) -> str | dict:
        import time

        from rarezas.llm.base import ProviderError

        if self.calls >= len(self.responses):
            raise ProviderError("FakeProvider: no quedan respuestas")
        item = self.responses[self.calls]
        self.calls += 1
        if self.delay_s:
            time.sleep(self.delay_s)
        return item

    def generate_structured(self, system: str, user: str, schema: dict) -> dict:
        from rarezas.llm.base import extract_json

        item = self._next()
        if isinstance(item, str):
            return extract_json(item)
        return dict(item)

    def generate_text(self, system: str, user: str, max_words: int) -> str:
        import json

        item = self._next()
        text = item if isinstance(item, str) else json.dumps(item)
        return " ".join(text.split()[:max_words])


class ScriptedEvalProvider:
    """Returns the corpus' expected filter for each query, in order."""

    name = "scripted"
    model = "scripted-model"

    def __init__(self, queries: list[dict] | None = None, wrong=()):
        if queries is None:
            from rarezas.eval import QUERIES_PATH, load_queries

            queries = load_queries(QUERIES_PATH, top_oid=1)
        self.queries = list(queries)
        self.wrong = set(wrong)
        self.calls = 0

    def generate_structured(self, system: str, user: str, schema: dict) -> dict:
        index = self.calls
        self.calls += 1
        if index in self.wrong:
            return {"nope": 1}
        expected = dict(self.queries[index]["expected"])
        if expected.get("clarify"):
            return {"clarify": "¿Cuál de las dos?"}
        return expected

    def generate_text(self, system: str, user: str, max_words: int) -> str:
        from rarezas.llm.base import ProviderError

        raise ProviderError("ScriptedEvalProvider no genera texto")


class RaisingProvider:
    """Provider that always fails, like a stopped Ollama server."""

    name = "raising"
    model = "raising-model"

    def generate_structured(self, system: str, user: str, schema: dict) -> dict:
        from rarezas.llm.base import ProviderError

        raise ProviderError("no se pudo conectar con el modelo")

    def generate_text(self, system: str, user: str, max_words: int) -> str:
        from rarezas.llm.base import ProviderError

        raise ProviderError("no se pudo conectar con el modelo")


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
