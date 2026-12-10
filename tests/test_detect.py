import numpy as np
import pandas as pd

from rarezas.config import load_config
from rarezas.detect import _duplicates_of_sharp, _valid, detect_all, detect_tile
from rarezas.imageio import nodata_mask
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


def test_diffuse_pass_without_a_sharp_pass_keeps_everything():
    # A faint smooth tile can reach the diffuse threshold while the nominal
    # pass finds nothing; the duplicate test must not compare against None.
    diffuse = np.array(
        [(100.0, 100.0, 10.0, 90.0, 90.0, 110.0, 110.0)],
        dtype=[(name, "f8") for name in ("x", "y", "flux", "xmin", "ymin", "xmax", "ymax")],
    )
    assert not _duplicates_of_sharp(diffuse, None).any()
    assert not _duplicates_of_sharp(pd.DataFrame(), None).any()


def test_threshold_is_sigma_units():
    # With err=bkg.rms() SEP reads thresh in sigma.  3.5 reproduces the old
    # absolute-threshold operating point; 1.5 flooded the catalogue with noise.
    cfg = load_config()
    assert cfg["detect"]["threshold_sigma"] == 3.5
    assert cfg["detect"]["minarea"] == 5
    assert cfg["detect"]["deblend_cont"] == 0.005


def test_nodata_mask_marks_only_the_black_floor():
    rgb = np.full((10, 10, 3), 20, dtype=np.uint8)
    rgb[:, :2] = 0
    mask = nodata_mask(rgb)
    assert mask[:, :2].all()
    assert not mask[:, 2:].any()


def test_black_padding_does_not_produce_sources():
    rng = np.random.default_rng(1)
    lum = rng.normal(20, 1, (128, 128)).astype(np.float32)
    lum[:, 64:] = 0.0
    lum[40:44, 90:94] = 5.0  # a bump a background fit would turn into a source
    mask = nodata_mask(np.repeat(lum[..., None], 3, axis=2))
    df = detect_tile(lum, Tile(0, 0, 0, 128, 128), load_config(), nodata=mask)
    assert df.empty or bool((df["x"] < 64).all())


def test_tile_filling_object_is_only_rejected_when_it_touches_the_border():
    cfg = load_config()
    tile = Tile(0, 0, 0, 512, 512)
    fields = [(name, "f8") for name in ("x", "y", "xmin", "ymin", "xmax", "ymax")]
    objects = np.array(
        [
            # A 440 px galaxy centred in the tile: big, but it stops short of
            # the edges and used to be deleted as a background artifact.
            (256.0, 256.0, 36.0, 36.0, 476.0, 476.0),
            # A detection filling the tile and running into its border.
            (256.0, 256.0, 0.0, 0.0, 511.0, 511.0),
        ],
        dtype=fields,
    )
    assert list(_valid(objects, None, tile, cfg)) == [True, False]


def test_saturation_fraction_counts_clipped_core():
    rng = np.random.default_rng(0)
    lum = rng.normal(20, 1, (96, 96)).astype(np.float32)
    yy, xx = np.mgrid[0:96, 0:96]
    lum[(xx - 48) ** 2 + (yy - 48) ** 2 <= 64] = 255.0
    tile = Tile(0, 0, 0, 96, 96)
    # The ceiling is what makes 250 on an 8-bit frame meaningful; on 16-bit
    # data the same fraction lands at 64250 instead.
    df = detect_tile(lum, tile, load_config(), ceiling=255.0)
    assert len(df) >= 1
    row = df.iloc[(df["x"] - 48).abs().argmin()]
    assert row["saturation_frac"] > 0.5
