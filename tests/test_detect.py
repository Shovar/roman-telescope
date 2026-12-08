import numpy as np

from rarezas.config import load_config
from rarezas.detect import detect_all, detect_tile
from rarezas.ingest import Tile, tile_grid


def test_finds_injected_stars_at_known_positions(synthetic_scene, synthetic_image):
    tiles = tile_grid(3000, 3000, 512, 64)
    dets = detect_all(synthetic_image, tiles, load_config())
    for inj in synthetic_scene.objects:
        dist2 = (dets.x - inj.x) ** 2 + (dets.y - inj.y) ** 2
        # An arc or tail is a partial shape: its detected centroid need not sit on
        # the analytic ring center. The honest assertion is a detection inside the
        # injected footprint.
        footprint = (inj.radius + 8.0) ** 2
        assert (dist2 <= footprint).any(), inj.kind
    assert dets.fwhm.min() > 1.0


def test_blank_tile_yields_nothing():
    noise = np.random.default_rng(0).normal(0, 1, (512, 512)).astype(np.float32)
    tile = Tile(0, 0, 0, 512, 512)
    assert len(detect_tile(noise, tile, load_config())) == 0


def test_threshold_is_1_5_sigma():
    cfg = load_config()
    assert cfg["detect"]["threshold_sigma"] == 1.5
    assert cfg["detect"]["minarea"] == 5
