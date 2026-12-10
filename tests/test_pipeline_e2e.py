import numpy as np
import pandas as pd
import pytest

from rarezas.config import load_config
from rarezas.pipeline import run_pipeline
from rarezas.tables import read_parquet
from rarezas.zoobot import FEATURES, load_embeddings, read_classified_objects


@pytest.mark.slow
def test_pipeline_classifies_every_detected_object(synthetic_run):
    objects = read_classified_objects(synthetic_run)
    assert len(objects) > 0
    values = objects[list(FEATURES)].to_numpy()
    assert np.isfinite(values).all()
    assert ((values >= 0) & (values <= 1)).all()
    assert len(load_embeddings(synthetic_run, objects)) == len(objects)


@pytest.mark.slow
def test_ranking_reproducible(tmp_path, synthetic_image):
    cfg = load_config()
    cfg["classify"]["device"] = "cpu"
    a = run_pipeline(synthetic_image, cfg, run_id="rep1", runs_dir=tmp_path)
    b = run_pipeline(synthetic_image, cfg, run_id="rep2", runs_dir=tmp_path)
    sa = read_parquet(a.objects)[["oid", "score"]].sort_values("oid").reset_index(drop=True)
    sb = read_parquet(b.objects)[["oid", "score"]].sort_values("oid").reset_index(drop=True)
    pd.testing.assert_frame_equal(sa, sb, atol=1e-5)


@pytest.mark.slow
def test_run_log_records_cost(synthetic_run):
    log = pd.read_csv(synthetic_run.log)
    assert {"step", "seconds", "rss_mb"} <= set(log.columns)
    assert log.seconds.sum() < 1800 and log.rss_mb.max() < 16384
