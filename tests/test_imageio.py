import numpy as np
from PIL import Image

from rarezas.detect import saturation_level
from rarezas.imageio import load_float, load_rgb


def test_uint16_tiff_keeps_native_range(tmp_path):
    data = np.array([[1000, 40000], [65535, 0]], dtype=np.uint16)
    path = tmp_path / "u16.tiff"
    Image.fromarray(data).save(path)
    loaded = load_float(path)
    assert loaded.dtype == "uint16"
    assert loaded.ceiling == 65535.0
    assert loaded.rgb.shape == (2, 2, 3)
    assert loaded.rgb[0, 1, 0] == 40000.0  # not divided by 257


def test_float_tiff_keeps_negative_and_large_values(tmp_path):
    data = np.array([[-2.0, 0.5], [12.0, 3.0]], dtype=np.float32)
    path = tmp_path / "float.tiff"
    Image.fromarray(data, mode="F").save(path)
    loaded = load_float(path)
    assert loaded.ceiling is None
    assert loaded.rgb[0, 0, 0] == -2.0
    assert loaded.rgb[1, 0, 0] == 12.0


def test_fits_uint16_is_read_and_cropped(tmp_path):
    fits = __import__("astropy.io.fits", fromlist=["fits"])
    data = np.zeros((10, 20), dtype=np.uint16)
    data[5, 10] = 64250
    path = tmp_path / "frame.fits"
    fits.writeto(path, data, overwrite=True)
    loaded = load_float(path, crop=(5, 0, 10, 10))
    assert loaded.dtype == "uint16"
    assert loaded.ceiling == 65535.0
    assert loaded.size == (10, 10)
    assert loaded.rgb[5, 5, 0] == 64250.0


def test_fits_rgb_axis_order(tmp_path):
    fits = __import__("astropy.io.fits", fromlist=["fits"])
    data = np.zeros((3, 4, 5), dtype=np.float32)
    data[0] = 1.0
    data[2] = 3.0
    path = tmp_path / "rgb.fits"
    fits.writeto(path, data, overwrite=True)
    loaded = load_float(path)
    assert loaded.rgb.shape == (4, 5, 3)
    assert loaded.rgb[0, 0, 0] == 1.0
    assert loaded.rgb[0, 0, 2] == 3.0


def test_saturation_level_scales_with_ceiling():
    cfg = {"filter": {"saturation_value": None, "saturation_frac": 0.98}}
    assert saturation_level(cfg, 255.0) == 255.0 * 0.98
    assert saturation_level(cfg, 65535.0) == 65535.0 * 0.98
    assert saturation_level(cfg, None) is None
    cfg["filter"]["saturation_value"] = 500
    assert saturation_level(cfg, 65535.0) == 500.0


def test_display_stretch_is_8bit(tmp_path):
    data = np.array([[0, 65535], [20000, 40000]], dtype=np.uint16)
    path = tmp_path / "u16.tiff"
    Image.fromarray(data).save(path)
    out = load_rgb(path)
    assert out.mode == "RGB"
    assert np.asarray(out).dtype == np.uint8
