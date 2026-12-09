import shutil
from pathlib import Path

import pytest
from streamlit.testing.v1 import AppTest

from app import detail_image, load_objects, marker_color, marker_radius
from rarezas.config import load_run
from rarezas.tables import SchemaError, read_parquet, write_parquet

APP = Path(__file__).resolve().parents[1] / "app.py"


def test_marker_scale_is_bounded():
    for score in (0.0, 0.5, 1.0):
        assert all(0 <= channel <= 255 for channel in marker_color(score))
    assert 1 <= marker_radius(1) <= 12


def test_detail_falls_back_when_original_missing(synthetic_run, synthetic_image, tmp_path):
    root = Path(shutil.copytree(synthetic_run.root, tmp_path / "run"))
    run = load_run(root)
    moved = tmp_path / "gone.png"
    run.config.write_text(
        run.config.read_text().replace(str(synthetic_image), str(moved))
    )
    img, original = detail_image(run, 0)
    assert img.size == (96, 96) and original is False


def test_missing_column_gives_readable_error(synthetic_run, tmp_path):
    run = load_run(Path(shutil.copytree(synthetic_run.root, tmp_path / "run2")))
    df = read_parquet(run.objects).drop(columns=["s_morph"])
    write_parquet(df, run.objects)
    with pytest.raises(SchemaError, match="reejecuta"):
        load_objects(run)


def test_app_renders_ranking_and_detail(synthetic_run):
    at = AppTest.from_file(APP, default_timeout=30)
    at.session_state["run_root"] = str(synthetic_run.root)
    at.run()
    assert not at.exception
    assert at.selectbox and at.button


def test_detail_image_uses_original_when_present(synthetic_run):
    img, original = detail_image(synthetic_run, 0)
    assert original is True
    assert img.size[0] > 0 and img.size[1] > 0
