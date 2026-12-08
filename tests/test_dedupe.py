import numpy as np
import pandas as pd

from rarezas.config import load_config
from rarezas.detect import detect_all
from rarezas.filtering import dedupe
from rarezas.ingest import tile_grid


def test_object_on_tile_edge_detected_once(synthetic_image):
    dets = detect_all(synthetic_image, tile_grid(3000, 3000, 512, 64), load_config())
    kept = dedupe(dets, radius=3)
    assert (kept.groupby("tile_id").size().sum()) == len(kept)
    dist = np.hypot(kept.x.values[:, None] - kept.x.values[None, :],
                    kept.y.values[:, None] - kept.y.values[None, :])
    assert (dist[~np.eye(len(kept), dtype=bool)] >= 3).all()


def test_keeps_largest_and_flags_merged():
    dets = pd.DataFrame({"x": [100.0, 101.0, 100.5, 500.0], "y": [100.0, 100.0, 101.0, 500.0],
                         "npix": [10, 40, 12, 9], "flux": [1, 4, 1, 1], "tile_id": [0, 1, 1, 2]})
    kept = dedupe(dets, radius=3)
    assert len(kept) == 2
    # Row-wise .iloc upcasts mixed dtypes; read the columns directly.
    assert kept["npix"].iloc[0] == 40 and kept["flags"].iloc[0] & 4
    assert kept["flags"].iloc[1] == 0
