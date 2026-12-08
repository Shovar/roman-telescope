import pandas as pd

from rarezas.cli import main
from rarezas.tables import OBJECT_SCHEMA, read_parquet


def test_run_writes_objects_parquet(tmp_path, synthetic_image):
    from rarezas.cli import main as cli_main

    assert cli_main(["run", "--image", str(synthetic_image), "--run-id", "h1",
                     "--runs-dir", str(tmp_path)]) == 0
    objs = read_parquet(tmp_path / "h1" / "objects.parquet")
    assert len(objs) > 100
    assert set(OBJECT_SCHEMA) <= set(objs.columns)
    assert {"x", "y", "area", "ellipticity", "flags", "oid"} <= set(objs.columns)
    assert (tmp_path / "h1" / "tiles.parquet").exists()


def test_steps_are_resumable(tmp_path, synthetic_image):
    main(["run", "--image", str(synthetic_image), "--run-id", "h1b",
          "--runs-dir", str(tmp_path), "--steps", "ingest"])
    assert (tmp_path / "h1b" / "tiles.parquet").exists()
    assert not (tmp_path / "h1b" / "objects.parquet").exists()
    main(["run", "--image", str(synthetic_image), "--run-id", "h1b",
          "--runs-dir", str(tmp_path), "--steps", "detect"])
    assert (tmp_path / "h1b" / "objects.parquet").exists()
