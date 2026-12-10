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
    # A saturated core is kept and flagged: dropping it threw away the
    # nucleus of every bright galaxy in a stretched press JPEG.
    sat = near.assign(x=[200.], saturation_frac=[0.07])
    kept_sat = apply_filters(sat, 512, 512, cfg)
    assert len(kept_sat) == 1 and kept_sat["flags"].iloc[0] & 2
    flagged = near.assign(x=[200.], saturation_frac=[0.02])
    assert apply_filters(flagged, 512, 512, cfg)["flags"].iloc[0] & 2
    # The drop is still available when the image really is unusable there.
    strict = load_config()
    strict["filter"]["saturation_drop"] = 0.05
    assert len(apply_filters(sat, 512, 512, strict)) == 0


def test_diffraction_spike_is_dropped():
    cfg = load_config()
    base = {"y": [300.], "fwhm": [5.0], "flux": [300.], "peak": [1.0], "npix": [99], "tile_id": [0]}
    galaxy = pd.DataFrame({**base, "x": [200.], "a": [5.0], "b": [4.0]})
    spike = pd.DataFrame(
        {**base, "x": [100.], "fwhm": [24.0], "flux": [100000.0], "peak": [100.0],
         "a": [100.0], "b": [2.5]}
    )
    out = apply_filters(pd.concat([spike, galaxy], ignore_index=True), 512, 512, cfg)
    assert len(out) == 1 and out["x"].iloc[0] == 200


def test_cap_keeps_large_objects_not_only_bright_ones():
    cfg = load_config()
    cfg["filter"]["max_objects"] = 2
    many = pd.DataFrame({
        "x": [100.0, 200.0, 300.0], "y": [300.0] * 3, "fwhm": [9.0] * 3,
        "flux": [1000.0, 10.0, 10.0], "peak": [0.01] * 3, "npix": [99, 99, 5000],
        "area": [99.0, 99.0, 5000.0], "tile_id": [0] * 3,
    })
    out = apply_filters(many, 512, 512, cfg)
    assert 300.0 in set(out["x"])


def test_cap_keeps_brightest():
    cfg = load_config()
    cfg["filter"]["max_objects"] = 2
    many = pd.DataFrame({"x": np.arange(200.0, 210.0), "y": [300.] * 10, "fwhm": [9.] * 10,
                         "flux": np.arange(10.), "peak": [0.01] * 10, "npix": [99] * 10, "tile_id": [0] * 10})
    out = apply_filters(many, 512, 512, cfg)
    assert list(out.flux) == [9, 8]
