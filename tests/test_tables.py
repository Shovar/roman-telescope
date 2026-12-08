import pandas as pd
import pytest

from rarezas.config import load_config, new_run
from rarezas.tables import (
    OBJECT_SCHEMA,
    SchemaError,
    read_objects,
    read_parquet,
    write_objects,
    write_parquet,
)


def test_write_objects_fills_uncomputed_columns(tmp_path, synthetic_image):
    run = new_run(synthetic_image, load_config(), run_id="t", runs_dir=tmp_path / "runs")
    dets = pd.DataFrame({"x": [10.0, 20.0], "y": [30.0, 40.0]})
    write_objects(dets, run)
    saved = read_parquet(run.objects)
    assert list(saved.columns) == list(OBJECT_SCHEMA)
    assert saved["neighbors"].map(len).eq(0).all()
    assert saved["neighbor_dist"].map(len).eq(0).all()
    assert saved["oid"].notna().all()


def test_read_objects_rejects_stale_schema(tmp_path, synthetic_image):
    run = new_run(synthetic_image, load_config(), run_id="t2", runs_dir=tmp_path / "runs")
    write_objects(pd.DataFrame({"x": [1.0], "y": [2.0]}), run)
    df = read_parquet(run.objects).drop(columns=["s_morph"])
    write_parquet(df, run.objects)
    with pytest.raises(SchemaError, match="reejecuta"):
        read_objects(run)
