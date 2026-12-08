import pytest
import yaml
from pathlib import Path
from PIL import Image

from rarezas.config import ConfigError, load_config, new_run


def test_defaults_and_override(tmp_path):
    cfg = load_config()
    assert cfg["tile"]["size"] == 512 and cfg["seed"] == 42
    assert abs(sum(cfg["score"]["weights"].values()) - 1.0) < 1e-9
    override = tmp_path / "c.yaml"
    override.write_text("score:\n  lof_k: 5\n")
    assert load_config(override)["score"]["lof_k"] == 5


def test_unknown_key_is_error(tmp_path):
    bad = tmp_path / "c.yaml"
    bad.write_text("tile:\n  tamano: 512\n")
    with pytest.raises(ConfigError):
        load_config(bad)


def test_new_run_writes_config_and_dirs(tmp_path):
    image = tmp_path / "img.png"
    Image.new("RGB", (32, 32), (5, 5, 5)).save(image)
    run = new_run(image, load_config(), run_id="r1", runs_dir=tmp_path / "runs")
    assert run.objects.parent.name == "r1" and run.cutouts.is_dir()
    saved = yaml.safe_load(run.config.read_text())
    assert saved["seed"] == 42 and len(saved["image"]["sha256"]) == 64
