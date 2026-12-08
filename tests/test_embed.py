import numpy as np

from rarezas.cache import EmbeddingCache
from rarezas.config import load_config
from rarezas.embed import embed_all
from rarezas.tables import read_parquet


def test_shape_and_unit_norm(fake_embedder, synthetic_run):
    vectors = embed_all(synthetic_run, load_config(), embedder=fake_embedder)
    n = len(read_parquet(synthetic_run.objects))
    assert vectors.shape == (n, 384) and vectors.dtype == np.float32
    assert np.allclose(np.linalg.norm(vectors, axis=1), 1.0, atol=1e-5)


def test_cache_avoids_recompute(fake_embedder, synthetic_run, tmp_path):
    cfg = load_config()
    cfg["paths"]["cache"] = str(tmp_path / "cache")
    embed_all(synthetic_run, cfg, embedder=fake_embedder)
    calls = fake_embedder.calls
    embed_all(synthetic_run, cfg, embedder=fake_embedder)
    assert fake_embedder.calls == calls


def test_cache_key_includes_model_name(tmp_path):
    cache = EmbeddingCache(tmp_path / "c.sqlite3")
    cache.put("dinov2-small:abc", np.ones(384, dtype=np.float32))
    assert cache.get("dinov2-small:abc") is not None
    assert cache.get("dinov2-base:abc") is None
