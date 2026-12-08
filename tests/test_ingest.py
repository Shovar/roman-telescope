import numpy as np
import pytest
from PIL import Image

from rarezas.config import load_config, new_run, sha256_file
from rarezas.ingest import Tile, ingest, tile_grid
from rarezas.imageio import load_rgb
from rarezas.tables import read_parquet


def test_tile_grid_covers_image_without_gaps():
    tiles = tile_grid(3000, 3000, 512, 64)
    for tile in tiles:
        assert tile.w <= 512 and tile.h <= 512
    covered = np.zeros((3000, 3000), dtype=bool)
    for t in tiles:
        covered[t.y0:t.y0 + t.h, t.x0:t.x0 + t.w] = True
    assert covered.all()
    assert tiles[0].x0 == 0 and max(t.x0 + t.w for t in tiles) == 3000
    assert tiles[1].x0 == 448  # 512 - 64


@pytest.mark.parametrize("mode", ["P", "L", "LA", "CMYK", "I;16"])
def test_load_rgb_normalizes_modes(tmp_path, mode):
    src = Image.new("RGB", (64, 64), (10, 20, 30)).convert(mode)
    path = tmp_path / "img.tiff"
    src.save(path, format="TIFF")
    out = load_rgb(path)
    assert out.mode == "RGB" and out.size == (64, 64)


def test_ingest_writes_manifest_preview_and_leaves_original(synthetic_image, tmp_path):
    before = sha256_file(synthetic_image)
    run = new_run(synthetic_image, load_config(), run_id="ing", runs_dir=tmp_path / "runs")
    ingest(synthetic_image, run, load_config())
    assert sha256_file(synthetic_image) == before
    df = read_parquet(run.tiles)
    assert len(df) > 1
    assert max(Image.open(run.preview).size) <= 1600
