from pathlib import Path

import pandas as pd
import pytest
from PIL import Image

from rarezas.report import contact_sheet
from rarezas.tables import read_parquet


def test_sheet_has_top_n_in_score_order(synthetic_run, tmp_path):
    out = contact_sheet(synthetic_run, top=10, out=tmp_path / "top.png")
    img = Image.open(out)
    assert img.size == (5 * 120, 2 * 130)
    rows = pd.read_csv(tmp_path / "top.csv")
    objs = read_parquet(synthetic_run.objects)
    best = objs.sort_values(["score", "oid"], ascending=[False, True]).drop_duplicates("group_id")
    expected = (
        best.sort_values(["group_score", "group_id"], ascending=[False, True])
        .head(10)["group_id"]
        .astype(int)
        .tolist()
    )
    assert list(rows.group_id) == expected
    assert (rows.oid == rows.best_oid).all()
    assert rows.score.is_monotonic_decreasing


def test_group_sheet_shows_the_cutout_that_was_classified(tmp_path):
    from types import SimpleNamespace
    from rarezas.tables import write_objects

    run = SimpleNamespace(root=tmp_path, objects=tmp_path / "objects.parquet", cutouts=tmp_path / "cutouts")
    run.cutouts.mkdir()
    write_objects(pd.DataFrame({
        "oid": [1, 2], "group_id": [1, 1], "group_size": [2, 2],
        "score": [0.2, 0.9], "group_score": [0.9, 0.9],
    }), run)
    pd.DataFrame({"oid": [1, 2], "score": [0.2, 0.9]}).to_parquet(
        tmp_path / "morphology.parquet", index=False
    )
    Image.new("RGB", (20, 20), "red").save(run.cutouts / "group_1.png")
    Image.new("RGB", (20, 20), "blue").save(run.cutouts / "2.png")
    out = contact_sheet(run, top=1, out=tmp_path / "sheet.png")
    assert Image.open(out).getpixel((20, 20)) == (0, 0, 255)
    rows = pd.read_csv(tmp_path / "sheet.csv")
    assert rows.loc[0, "oid"] == 2
    assert rows.loc[0, "group_id"] == 1


def test_report_rejects_legacy_run_without_classification(tmp_path):
    from types import SimpleNamespace
    from rarezas.tables import SchemaError, write_objects

    run = SimpleNamespace(root=tmp_path, objects=tmp_path / "objects.parquet")
    write_objects(pd.DataFrame({"oid": [1], "score": [0.9]}), run)
    with pytest.raises(SchemaError, match="Zoobot"):
        contact_sheet(run, top=1, out=tmp_path / "sheet.png")
