from pathlib import Path

import pytest

FIXTURES = Path(__file__).parent / "fixtures"
GENERATED = FIXTURES / "generated"


@pytest.fixture(scope="session")
def synthetic_scene():
    from make_synthetic import make_scene

    return make_scene(seed=42)


@pytest.fixture(scope="session")
def synthetic_image(synthetic_scene):
    from make_synthetic import save_scene

    png, _ = save_scene(synthetic_scene, GENERATED)
    return png
