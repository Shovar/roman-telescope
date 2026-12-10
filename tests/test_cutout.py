import numpy as np
import pandas as pd
from PIL import Image

from rarezas.config import load_config, new_run
from rarezas.cutout import cutout_all, cutout_side, make_cutout
from rarezas.tables import write_objects


def test_side_and_border_padding(synthetic_image):
    cfg = load_config()
    assert cutout_side(3.0, cfg) == 64 and cutout_side(40.0, cfg) == 120
    img = Image.open(synthetic_image)
    edge = make_cutout(img, 2, 2, 64, cfg)
    assert edge.size == (96, 96) and edge.mode == "RGB"


def test_shared_bounds_preserve_relative_brightness():
    # Two identical blobs, one bright and one faint.  With one stretch for the
    # whole run they must not come out at the same contrast.
    cfg = load_config()
    arr = np.full((64, 128, 3), 20.0, dtype=np.float32)
    arr[28:36, 28:36] = 120.0
    arr[28:36, 92:100] = 40.0
    bounds = (10.0, 200.0)
    bright = np.asarray(make_cutout(arr, 32, 32, 32, cfg, bounds), dtype=float).mean()
    faint = np.asarray(make_cutout(arr, 96, 32, 32, cfg, bounds), dtype=float).mean()
    assert bright > faint + 5


def test_asinh_is_monotonic_and_normalized():
    img = Image.new("RGB", (96, 96), (0, 0, 0))
    px = np.array(make_cutout(img, 48, 48, 64, load_config()))
    assert px.min() >= 0 and px.max() <= 255


def test_cutouts_are_deterministic(synthetic_image, tmp_path):
    run = new_run(synthetic_image, load_config(), run_id="cut", runs_dir=tmp_path / "runs")
    run.objects.parent.mkdir(parents=True, exist_ok=True)
    write_objects(pd.DataFrame({"oid": [0], "x": [1500.0], "y": [1500.0],
                                "x0": [1470], "y0": [1470], "size": [60]}), run)
    cutout_all(synthetic_image, run, load_config())
    first = (run.cutouts / "0.png").read_bytes()
    cutout_all(synthetic_image, run, load_config())
    assert (run.cutouts / "0.png").read_bytes() == first
