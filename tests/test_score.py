import numpy as np
import pandas as pd
import pytest

from rarezas.config import load_config
from rarezas.score import interest_scores, score_all
from support import make_objects


def test_planted_outlier_scores_high():
    rng = np.random.default_rng(0)
    # Embeddings are compared by cosine: plant an ANGULAR outlier (a tight cone
    # plus one antipodal vector), not a large-magnitude Euclidean one, which is
    # not unusual in direction and LOF is right to ignore.
    base = rng.normal(0, 1, 12)
    base /= np.linalg.norm(base)
    cluster = base + rng.normal(0, 0.05, (200, 12))
    x = np.vstack([cluster, -10.0 * base])
    objs = make_objects(201).assign(C=1.0, A=0.5, S=0.2, ellipticity=0.0)
    out = score_all(objs, x, load_config())
    assert out.score.iloc[-1] == out.score.max()
    assert out.s_lof.iloc[-1] == pytest.approx(1.0)


def test_degenerate_populations():
    cfg = load_config()
    for n in (3, 8, 50):
        out = score_all(make_objects(n), np.random.default_rng(0).normal(size=(n, 12)), cfg)
        assert out.score.notna().all() and out.score.between(0, 1).all()
    flat = make_objects(30).assign(C=1.0, A=0.5, S=0.2, ellipticity=0.0)  # MAD = 0
    out = score_all(flat, np.random.default_rng(0).normal(size=(30, 12)), cfg)
    assert np.isfinite(out.s_morph).all()


def test_weights_and_normalization():
    cfg = load_config()
    out = score_all(make_objects(120), np.random.default_rng(1).normal(size=(120, 12)), cfg)
    assert np.allclose(out.score, 0.4 * out.s_lof + 0.4 * out.s_iso + 0.2 * out.s_morph, atol=1e-6)
    for col in ("s_lof", "s_iso", "s_morph"):
        assert out[col].between(0, 1).all()
    assert len(out.neighbors.iloc[0]) == 8 and len(out.neighbor_dist.iloc[0]) == 8
    assert out.oid.iloc[0] not in out.neighbors.iloc[0]


def test_interest_prefers_large_coloured_non_stellar():
    objects = pd.DataFrame(
        {
            "npix": [40, 20000, 50000],
            "color_index": [0.0, 0.9, 0.1],
            "A": [0.1, 0.9, 0.1],
            "ellipticity": [0.05, 0.7, 0.05],
            "group_size": [1, 1, 1],
            "p_star": [np.nan, np.nan, 0.9],
        }
    )
    score = interest_scores(objects, load_config())
    assert score[1] > score[0]
    assert score[2] < score[1]


def test_deterministic():
    X = np.random.default_rng(3).normal(size=(150, 12))
    a = score_all(make_objects(150), X, load_config())
    b = score_all(make_objects(150), X, load_config())
    pd.testing.assert_series_equal(a.score, b.score)
    pd.testing.assert_series_equal(a.s_iso, b.s_iso)
