import numpy as np
import pandas as pd

from rarezas.config import load_config
from rarezas.filtering import apply_filters


def test_psf_like_point_is_dropped_and_winged_is_kept():
    cfg = load_config()
    psf = pd.DataFrame({"x": [100.], "y": [100.], "fwhm": [2.5], "flux": [7.1], "peak": [1.], "npix": [12], "tile_id": [0]})
    wing = psf.assign(flux=[40.], fwhm=[5.0])
    assert len(apply_filters(psf, 512, 512, cfg)) == 0
    assert len(apply_filters(wing, 512, 512, cfg)) == 1


def test_border_and_saturation_thresholds():
    cfg = load_config()
    # flux/peak must exceed 1.3*fwhm^2 (~105 for fwhm=9), or the object is a star.
    edge = pd.DataFrame({"x": [4.], "y": [100.], "fwhm": [9.], "flux": [200.], "peak": [1.], "npix": [90], "tile_id": [0]})
    near = edge.assign(x=[12.])
    kept = apply_filters(pd.concat([edge, near]), 512, 512, cfg)
    assert len(kept) == 1 and kept["flags"].iloc[0] & 1
    sat = near.assign(x=[200.], saturation_frac=[0.07])
    assert len(apply_filters(sat, 512, 512, cfg)) == 0
    flagged = near.assign(x=[200.], saturation_frac=[0.02])
    assert apply_filters(flagged, 512, 512, cfg)["flags"].iloc[0] & 2


def test_cap_keeps_brightest():
    cfg = load_config()
    cfg["filter"]["max_objects"] = 2
    many = pd.DataFrame({"x": np.arange(200.0, 210.0), "y": [300.] * 10, "fwhm": [9.] * 10,
                         "flux": np.arange(10.), "peak": [0.01] * 10, "npix": [99] * 10, "tile_id": [0] * 10})
    out = apply_filters(many, 512, 512, cfg)
    assert list(out.flux) == [9, 8]
