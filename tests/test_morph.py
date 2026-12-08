import numpy as np
from scipy import ndimage

from rarezas.config import load_config
from rarezas.morph import asymmetry, concentration, morph_all, smoothness
from rarezas.tables import read_parquet
from support import nearest_objects


def test_concentration_grows_with_central_concentration():
    # C = 5*log10(r80/r20) measures profile SHAPE, not size: two Gaussians of
    # different widths give the same C. Compare a flat disk with an exponential.
    r = np.arange(1, 21, dtype=float)
    uniform_disk = r
    exponential = r * np.exp(-r / 2.0)
    assert concentration(exponential) > concentration(uniform_disk)


def test_asymmetry_flags_lopsided_object():
    disk = np.zeros((64, 64))
    yy, xx = np.mgrid[:64, :64]
    disk[(xx - 32) ** 2 + (yy - 32) ** 2 < 100] = 1.0
    mask = disk > 0
    lopsided = disk.copy()
    lopsided[20:44, 40:56] += 0.8
    # A perfectly symmetric disk has exactly zero asymmetry, so "> 0" is wrong.
    assert asymmetry(lopsided, mask) > asymmetry(disk, mask) >= 0.0


def test_smoothness_lower_for_smooth_object():
    yy, xx = np.mgrid[:64, :64]
    smooth = np.exp(-((xx - 32) ** 2 + (yy - 32) ** 2) / 80.0)
    noisy = smooth + np.random.default_rng(0).normal(0, 0.2, (64, 64))
    mask = smooth > 0.05
    assert smoothness(noisy, mask) > smoothness(smooth, mask)


def test_morph_matches_rows_and_color_sign(synthetic_image, synthetic_run, synthetic_scene):
    out = morph_all(synthetic_image, synthetic_run, load_config())
    objs = read_parquet(synthetic_run.objects)
    assert len(out) == len(objs) and out.oid.equals(objs.oid)
    assert out.C.notna().all() and out.A.between(0, 2).all()
    oid_by_injected = {o.kind: nearest_objects(objs, [o])[0].oid for o in synthetic_scene.objects}
    red = [oid_by_injected[o.kind] for o in synthetic_scene.objects if o.color == "rojo"]
    blue = [oid_by_injected[o.kind] for o in synthetic_scene.objects if o.color == "azul"]
    assert out.set_index("oid").loc[red, "color_index"].mean() > 0
    assert out.set_index("oid").loc[blue, "color_index"].mean() < 0
