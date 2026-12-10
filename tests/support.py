"""Shared test doubles."""

from __future__ import annotations

from hashlib import sha256
from pathlib import Path

import numpy as np
import yaml
from PIL import Image

EMBED_DIM = 384

GOOD_JSON = '{"order_by":"score","limit":5}'

GOOD_TEXT = (
    "Este objeto destaca por una puntuación de rareza alta y una asimetría "
    "marcada frente al resto de la población. Su luz se concentra en un "
    "núcleo compacto con un disco tenue y un contorno algo irregular. Se "
    "parece a los objetos vecinos de la lista, aunque su silueta es más "
    "ladeada que la de ellos. Conviene revisar el recorte original para "
    "descartar una fusión en curso o un fragmento de una galaxia mayor."
)

VOCAB: dict = yaml.safe_load(
    (Path(__file__).parent.parent / "config" / "vocab.yaml").read_text()
)


class FakeEmbedder:
    """Deterministic stand-in for Embedder, keyed by image content."""

    def __init__(self, dim: int = EMBED_DIM):
        self.dim = dim
        self.model_name = "fake-dinov2"
        self.calls = 0

    def encode_batch(self, images: list[Image.Image], size: int = 224) -> np.ndarray:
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
        return item if isinstance(item, str) else json.dumps(item)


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


def write_fake_opencode(
    tmp_path, stdout: str = "", stderr: str = "", exit_code: int = 0
) -> Path:
    """Write an executable stand-in that logs argv/cwd and emits fixed output."""
    import shlex

    script = Path(tmp_path) / "fake_opencode"
    script.write_text(
        "#!/bin/sh\n"
        'printf "argv=%s\\n" "$*" >> "$0.log"\n'
        'printf "cwd=%s\\n" "$(pwd)" >> "$0.log"\n'
        f"printf '%s' {shlex.quote(stdout)}\n"
        f"printf '%s' {shlex.quote(stderr)} >&2\n"
        f"exit {exit_code}\n"
    )
    script.chmod(0o755)
    return script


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
