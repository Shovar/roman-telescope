from pathlib import Path

import pandas as pd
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
    assert list(rows.oid) == expected
    assert rows.score.is_monotonic_decreasing
