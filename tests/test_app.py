import shutil
from pathlib import Path

import pytest
from streamlit.testing.v1 import AppTest

from app import detail_image, load_objects, marker_color, marker_radius
from rarezas.config import load_run
from rarezas.tables import SchemaError, read_parquet, write_parquet

APP = Path(__file__).resolve().parents[1] / "app.py"


def test_view_orders_by_primary_class_confidence():
    import pandas as pd
    from app import _presentation_order

    rows = pd.DataFrame(
        {"oid": [1, 2, 3], "score": [0.9, 0.5, 0.1], "interest": [0.2, 0.95, 0.1]}
    )
    assert list(_presentation_order(rows)["oid"]) == [1, 2, 3]


def test_sidebar_filter_is_applied_before_search_limit():
    import pandas as pd
    from app import _execute_with_sidebar

    objects = pd.DataFrame({
        "oid": [1, 2, 3], "score": [0.9, 0.8, 0.7],
        "has-spiral-arms-euclid_yes": [0.1, 0.2, 0.9],
    })
    rows = _execute_with_sidebar(
        {"order_by": "score", "limit": 1},
        {"feature": "has-spiral-arms-euclid_yes", "feature_min": 0.5},
        objects, None, {}, {},
    )
    assert rows["oid"].tolist() == [3]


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
    assert at.text_input and at.button


def test_launcher_run_is_selected_by_default(tmp_path, monkeypatch):
    import app

    for name in ("older", "z-newer"):
        root = tmp_path / name
        root.mkdir()
        (root / "config.yaml").touch()
    monkeypatch.setattr(app, "RUNS_DIR", tmp_path)
    monkeypatch.setenv("RAREZAS_RUN_ID", "z-newer")
    selected = {}

    class Sidebar:
        def selectbox(self, label, options, *, key, index=0):
            selected["options"] = options
            return options[index]

    class Streamlit:
        session_state = {}
        sidebar = Sidebar()

    monkeypatch.setattr(app, "st", Streamlit())
    assert app._run_root() == tmp_path / "z-newer"
    assert selected["options"] == ["older", "z-newer"]


def test_detail_image_uses_original_when_present(synthetic_run):
    img, original = detail_image(synthetic_run, 0)
    assert original is True
    assert img.size[0] > 0 and img.size[1] > 0


def test_detail_image_uses_crop_coordinates_and_padding(synthetic_run, tmp_path):
    import yaml
    from PIL import Image
    from rarezas.tables import write_objects

    run = load_run(Path(shutil.copytree(synthetic_run.root, tmp_path / "cropped")))
    image = Image.new("RGB", (100, 100), "black")
    image.putpixel((60, 60), (255, 0, 0))
    path = tmp_path / "source.png"
    image.save(path)
    cfg = yaml.safe_load(run.config.read_text())
    cfg["image"].update(path=str(path), crop=[50, 50, 40, 40], width=40, height=40)
    run.config.write_text(yaml.safe_dump(cfg))
    objects = load_objects(run)
    objects.loc[objects["oid"] == 0, ["x", "y", "kron_radius", "area"]] = [10, 10, 0, 1]
    write_objects(objects, run)
    detail, original = detail_image(run, 0)
    assert original
    assert detail.getpixel((32, 32)) == (255, 0, 0)
    assert detail.getpixel((0, 0)) == (0, 0, 0)


def test_preview_draws_boxes_at_detected_bounds(synthetic_run):
    import pandas as pd
    from app import annotated_preview

    image = annotated_preview(
        synthetic_run,
        pd.DataFrame([{"x": 42, "y": 52, "kron_radius": 0, "area": 1}]),
    )
    width = image.width
    import yaml

    meta = yaml.safe_load(synthetic_run.config.read_text())["image"]
    x = round(10 * width / meta["width"])
    y = round(20 * image.height / meta["height"])
    assert image.getpixel((x, y)) == (255, 215, 0)


def test_preview_marks_the_real_footprint(synthetic_run):
    import pandas as pd
    import yaml
    from app import annotated_preview

    rows = pd.DataFrame(
        [
            {
                "x": 42, "y": 52, "x0": 30, "y0": 40, "size": 10,
                "kron_radius": 0, "area": 1,
            }
        ]
    )
    image = annotated_preview(synthetic_run, rows)
    meta = yaml.safe_load(synthetic_run.config.read_text())["image"]
    sy = image.height / meta["height"]
    assert image.getpixel((round(30 * image.width / meta["width"]), round(40 * sy))) == (
        255,
        215,
        0,
    )
    # The old marker used a 64 px centred box that drifted off the object.
    assert image.getpixel((round(12 * image.width / meta["width"]), round(40 * sy))) != (
        255,
        215,
        0,
    )


def test_preview_ignores_objects_outside_the_image(synthetic_run):
    import pandas as pd
    from app import annotated_preview

    baseline = annotated_preview(synthetic_run, pd.DataFrame())
    outside = pd.DataFrame(
        [
            {
                "x": 4005, "y": 42, "x0": 4000, "y0": 40, "size": 8,
                "kron_radius": 0, "area": 1,
            }
        ]
    )
    assert annotated_preview(synthetic_run, outside).tobytes() == baseline.tobytes()


def test_original_resolution_view_uses_full_cropped_image(synthetic_run, tmp_path):
    import pandas as pd
    import yaml
    from PIL import Image
    from app import annotated_preview

    run = load_run(Path(shutil.copytree(synthetic_run.root, tmp_path / "original")))
    path = tmp_path / "source.png"
    Image.new("RGB", (200, 150), "black").save(path)
    cfg = yaml.safe_load(run.config.read_text())
    cfg["image"].update(path=str(path), crop=[30, 20, 100, 80], width=100, height=80)
    run.config.write_text(yaml.safe_dump(cfg))
    rows = pd.DataFrame([{"x": 42, "y": 42, "kron_radius": 0, "area": 1}])
    image = annotated_preview(run, rows, original=True)
    assert image.size == (100, 80)
    assert image.getpixel((10, 10)) == (255, 215, 0)


def test_app_filters_by_measured_shape(synthetic_run):
    objects = load_objects(synthetic_run)
    at = AppTest.from_file(APP, default_timeout=30)
    at.session_state["run_root"] = str(synthetic_run.root)
    at.run()
    at.selectbox(key="filter_forma").set_value("Muy alargada").run()
    shown = next(
        int(item.value.split(" de ")[1])
        for item in at.subheader
        if item.value.startswith("Objetos mostrados")
    )
    assert shown == int((objects["ellipticity"] >= 0.60).sum())
    assert shown < len(objects)
    assert not at.exception


def test_app_offers_zoobot_features(synthetic_run):
    at = AppTest.from_file(APP, default_timeout=30)
    at.session_state["run_root"] = str(synthetic_run.root)
    at.run()
    assert "Brazos espirales: sí" in at.selectbox(key="filter_feature").options
    at.selectbox(key="filter_feature").set_value("has-spiral-arms-euclid_yes").run()
    assert not at.exception


def test_app_shows_descriptions_based_on_measurements(synthetic_run):
    at = AppTest.from_file(APP, default_timeout=30)
    at.session_state["run_root"] = str(synthetic_run.root)
    at.run()
    assert not at.exception
    assert any("Elipticidad" in caption.value for caption in at.caption)
    assert all("rareza" not in text.value.lower() for text in at.title)


def test_description_does_not_invent_missing_measurements():
    import pandas as pd
    from app import describe_characteristics

    from rarezas.config import load_vocab
    text = describe_characteristics(
        pd.Series({"ellipticity": 0.6, "area": 42, "A": float("nan")}),
        load_vocab(),
    )
    assert "0.60" in text
    assert "42" in text
    assert "alargada" in text
    assert "nan" not in text.lower()
