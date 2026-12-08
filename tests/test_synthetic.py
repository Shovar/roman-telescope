import numpy as np
import pytest

from make_synthetic import make_scene


def test_deterministic_and_chromatic():
    a, b = make_scene(seed=42), make_scene(seed=42)
    assert np.array_equal(np.asarray(a.image), np.asarray(b.image))
    assert a.objects == b.objects
    assert a.image.mode == "RGB" and a.image.size == (3000, 3000)
    assert {o.kind for o in a.objects} >= {"ring", "merger", "arc", "tail"}
    assert len(a.objects) == 8
    assert {o.color for o in a.objects} == {"rojo", "azul"}


def test_injected_objects_are_marginal_and_cross_tiles():
    scene = make_scene(seed=42)
    assert all(3.5 <= o.contrast <= 8.5 for o in scene.objects)
    assert any(o.x % 512 < 40 or (o.x + o.radius) % 512 < 40 for o in scene.objects)
    assert max(o.radius for o in scene.objects) < 60
    assert all(0 <= o.x < scene.width and 0 <= o.y < scene.height for o in scene.objects)


def test_background_is_populated():
    scene = make_scene(seed=42)
    assert scene.n_background >= 350
    assert np.asarray(scene.image).std() > 0


@pytest.mark.parametrize("seed", [1, 7])
def test_seed_changes_scene(seed):
    assert not np.array_equal(np.asarray(make_scene(seed).image), np.asarray(make_scene(42).image))
