"""DINOv2 embeddings for object cutouts."""

from __future__ import annotations

import gc
from hashlib import sha256
from pathlib import Path

import numpy as np
from PIL import Image

from .cache import EmbeddingCache
from .config import RunPaths
from .tables import read_objects

EMBED_DIM = 384


class Embedder:
    """DINOv2-small CLS embeddings, L2-normalized."""

    def __init__(self, model_name: str = "facebook/dinov2-small", device: str = "auto"):
        self.model_name = model_name
        self.device = device
        self._model = None
        self._processor = None
        self._torch = None
        self._device = None

    def _load(self) -> None:
        if self._model is not None:
            return
        import torch
        from transformers import AutoImageProcessor, AutoModel

        if self.device == "auto":
            device = "mps" if torch.backends.mps.is_available() else "cpu"
        else:
            device = self.device
        self._torch = torch
        self._device = device
        self._processor = AutoImageProcessor.from_pretrained(self.model_name)
        self._model = AutoModel.from_pretrained(self.model_name).to(device).eval()

    def encode_batch(self, images: list[Image.Image], size: int = 224) -> np.ndarray:
        self._load()
        torch = self._torch
        # The stock processor resizes to 256 and center-crops to 224, dropping
        # ~12 % of every border.  For a cutout that is the object's outskirts,
        # so resize the whole field to the model input instead.
        inputs = self._processor(
            images=[im.convert("RGB") for im in images],
            return_tensors="pt",
            do_center_crop=False,
            size={"height": int(size), "width": int(size)},
        )
        inputs = {k: v.to(self._device) for k, v in inputs.items()}
        with torch.no_grad():
            outputs = self._model(**inputs)
        cls = outputs.last_hidden_state[:, 0, :]
        cls = torch.nn.functional.normalize(cls, p=2, dim=1)
        return cls.detach().cpu().numpy().astype(np.float32)

    def close(self) -> None:
        self._model = None
        self._processor = None
        if self._torch is not None and self._device == "mps":
            self._torch.mps.empty_cache()
        self._torch = None
        gc.collect()


def _key(png: Path, model_name: str, model_input: int) -> str:
    """Cache key: image bytes + model + preprocessing.

    Preprocessing is part of the key because the same PNG crops differently
    under a center crop and a full-frame resize; without it an old cache
    silently mixes both conventions.
    """
    digest = sha256(Path(png).read_bytes()).hexdigest()
    return f"{model_name}:full{int(model_input)}:{digest}"


def embed_all(
    run: RunPaths,
    cfg: dict,
    embedder: Embedder | None = None,
    cache_path: Path | None = None,
) -> np.ndarray:
    objects = read_objects(run)
    if embedder is None:
        embedder = Embedder(cfg["embed"]["model"], cfg["embed"].get("device", "auto"))
        owns = True
    else:
        owns = False
    model_name = getattr(embedder, "model_name", cfg["embed"]["model"])
    model_input = int(cfg["embed"].get("input_size", 224))

    cache_file = (
        Path(cache_path)
        if cache_path is not None
        else Path(cfg["paths"]["cache"]) / "embeddings.sqlite3"
    )
    cache = EmbeddingCache(cache_file)

    vectors: list[np.ndarray | None] = [None] * len(objects)
    pending: list[int] = []
    pending_paths: list[Path] = []
    for i, oid in enumerate(objects["oid"].tolist()):
        png = run.cutouts / f"{int(oid)}.png"
        if not png.exists():
            raise FileNotFoundError(f"falta el recorte {png}; ejecuta antes cutout")
        key = _key(png, model_name, model_input)
        cached = cache.get(key)
        if cached is not None:
            vectors[i] = cached
        else:
            pending.append(i)
            pending_paths.append(png)

    batch = int(cfg["embed"].get("batch", 128))
    try:
        for start in range(0, len(pending), batch):
            chunk_paths = pending_paths[start:start + batch]
            chunk_idx = pending[start:start + batch]
            chunk_images = [Image.open(p) for p in chunk_paths]
            try:
                encoded = embedder.encode_batch(chunk_images, size=model_input)
            finally:
                for im in chunk_images:
                    im.close()
            for j, idx in enumerate(chunk_idx):
                vec = np.asarray(encoded[j], dtype=np.float32)
                norm = float(np.linalg.norm(vec))
                if norm > 0:
                    vec = vec / norm
                vectors[idx] = vec
                cache.put(_key(chunk_paths[j], model_name, model_input), vec)
    finally:
        cache.close()
        if owns:
            embedder.close()

    matrix = np.stack(vectors).astype(np.float32)
    np.save(run.embeddings, matrix)
    return matrix
