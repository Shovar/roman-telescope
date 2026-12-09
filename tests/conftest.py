from pathlib import Path
import sys

import pytest

FIXTURES = Path(__file__).parent / "fixtures"
GENERATED = FIXTURES / "generated"
sys.path.insert(0, str(FIXTURES))
sys.path.insert(0, str(Path(__file__).parent))


@pytest.fixture(scope="session")
def synthetic_scene():
    from make_synthetic import make_scene

    return make_scene(seed=42)


@pytest.fixture(scope="session")
def synthetic_image(synthetic_scene):
    from make_synthetic import save_scene

    png, _ = save_scene(synthetic_scene, GENERATED)
    return png


@pytest.fixture(scope="session")
def synthetic_run(synthetic_image, tmp_path_factory):
    from rarezas.config import load_config
    from rarezas.pipeline import run_pipeline

    runs_dir = tmp_path_factory.mktemp("runs")
    return run_pipeline(
        synthetic_image, load_config(), run_id="synthetic", runs_dir=runs_dir
    )


@pytest.fixture(scope="session")
def run_fixture(synthetic_run):
    """Full synthetic run used by the eval tests."""
    return synthetic_run


@pytest.fixture(scope="session")
def row_fixture(objects_fixture):
    """One object sheet with scores, deviations, neighbours and flags."""
    import numpy as np
    import pandas as pd

    return pd.Series(
        {
            "oid": 0,
            "x": 100.0,
            "y": 200.0,
            "area": 120.0,
            "ellipticity": float(np.median(objects_fixture.ellipticity)),
            "C": float(np.median(objects_fixture.C)),
            "A": 0.72,
            "S": float(np.median(objects_fixture.S)),
            "score": 0.97,
            "s_lof": 0.91,
            "s_iso": 0.84,
            "s_morph": 0.70,
            "flags": 0,
            "color_index": 0.2,
            "neighbors": [3, 5, 7],
            "neighbor_dist": [0.11, 0.22, 0.33],
        }
    )


@pytest.fixture(scope="session")
def fake_embedder():
    from support import FakeEmbedder

    return FakeEmbedder()


@pytest.fixture(scope="session")
def objects_fixture():
    """60 objects with varied morphology, coordinates and scores."""
    import numpy as np
    import pandas as pd

    rng = np.random.default_rng(7)
    n = 60
    color_index = rng.uniform(0.06, 0.4, n)
    color_index[1::2] *= -1.0
    return pd.DataFrame(
        {
            "oid": np.arange(n, dtype=np.int64),
            "x": rng.uniform(0, 3000, n),
            "y": rng.uniform(0, 3000, n),
            "area": rng.uniform(20, 3000, n),
            "ellipticity": rng.uniform(0.0, 0.8, n),
            "C": rng.uniform(0.2, 2.5, n),
            "A": rng.uniform(0.02, 1.2, n),
            "S": rng.uniform(0.01, 0.9, n),
            "score": rng.uniform(0.0, 1.0, n),
            "flags": np.zeros(n, dtype=np.int32),
            "color_index": color_index,
        }
    )


@pytest.fixture(scope="session")
def embeddings_fixture(objects_fixture):
    """Deterministic, L2-normalised vectors aligned with objects_fixture rows."""
    import numpy as np

    rng = np.random.default_rng(11)
    vectors = rng.normal(size=(len(objects_fixture), 384)).astype(np.float32)
    vectors /= np.linalg.norm(vectors, axis=1, keepdims=True)
    return vectors


@pytest.fixture(scope="session")
def cfg_fixture():
    from rarezas.config import load_config

    cfg = load_config()
    cfg["image"] = {"width": 3000, "height": 3000}
    return cfg
