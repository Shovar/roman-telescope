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
def fake_embedder():
    from support import FakeEmbedder

    return FakeEmbedder()
