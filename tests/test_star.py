import numpy as np
import pandas as pd

from rarezas.star import attach_p_star, reference_sets, rerank_evidence, star_probability


def _scene(gap: float = 0.9):
    """Three tight star vectors and three tight galaxy vectors."""
    rng = np.random.default_rng(3)
    stars = np.array([[1.0, 0.0, 0.0]]) + 0.02 * rng.normal(size=(3, 3))
    galaxies = np.array([[0.0, 1.0, gap]]) + 0.02 * rng.normal(size=(3, 3))
    embeddings = np.vstack([stars, galaxies])
    embeddings /= np.linalg.norm(embeddings, axis=1, keepdims=True)
    objects = pd.DataFrame(
        {
            "oid": np.arange(6),
            "x": np.arange(6, dtype=float) * 100.0,
            "y": np.zeros(6),
            "score": np.full(6, 0.9),
        }
    )
    labels = pd.DataFrame(
        {
            "oid": np.arange(6),
            "x": objects["x"],
            "y": objects["y"],
            "label": ["estrella"] * 3 + ["canto"] * 3,
            "positivo_raro": [0, 0, 0, 1, 1, 1],
        }
    )
    return objects, embeddings, labels


def test_probability_is_high_on_stars_and_low_on_galaxies():
    objects, embeddings, labels = _scene()
    p = star_probability(objects, embeddings, labels)
    assert (p[:3] > 0.9).all()
    assert (p[3:] < 0.1).all()


def test_reference_objects_do_not_vote_for_themselves():
    objects, embeddings, labels = _scene()
    # A single star in the sky: with itself excluded there is no star evidence.
    one = objects.iloc[[0]].reset_index(drop=True)
    labels_one = labels.iloc[[0]].copy()
    labels_one["x"] = one["x"]
    p = star_probability(one, embeddings[[0]], labels_one)
    assert p[0] < 0.5


def test_p_star_can_be_attached_without_touching_the_score():
    objects, embeddings, labels = _scene()
    p = star_probability(objects, embeddings, labels)
    out = attach_p_star(objects, p)
    assert np.allclose(out["score"], objects["score"])
    assert (out.loc[:2, "p_star"] > 0.9).all()
    assert out["p_star"].max() <= 0.95


def test_rerank_keeps_the_first_page_and_demotes_stars_after_it():
    objects = pd.DataFrame(
        {
            "oid": np.arange(6),
            "group_id": np.arange(6),
            "score": np.array([1.0, 0.9, 0.8, 0.7, 0.6, 0.5]),
            "p_star": np.array([0.0, 0.0, 0.95, 0.0, 0.0, 0.0]),
        }
    )
    out = rerank_evidence(objects, alpha=0.5, min_rank=3)
    rank = out.set_index("oid")["display_rank"].to_dict()
    assert rank[0] == 1 and rank[1] == 2
    # score 0.8 with p_star 0.95 falls behind every clean low scorer.
    assert [oid for oid, _ in sorted(rank.items(), key=lambda kv: kv[1])] == [0, 1, 3, 4, 5, 2]


def test_rerank_uses_the_group_maximum_p_star_and_moves_members_together():
    objects = pd.DataFrame(
        {
            "oid": [10, 11, 12],
            "group_id": [10, 10, 12],
            "group_score": [0.9, 0.9, 0.8],
            "score": [0.9, 0.8, 0.8],
            "p_star": [0.1, 0.95, 0.0],
        }
    )
    out = rerank_evidence(objects, alpha=0.5, min_rank=1)
    assert out.loc[out["oid"].isin([10, 11]), "display_rank"].nunique() == 1
    assert out.loc[out["oid"] == 12, "display_rank"].item() < out.loc[
        out["oid"] == 10, "display_rank"
    ].item()


def test_reference_sets_match_by_position_not_oid():
    objects, embeddings, labels = _scene()
    shuffled = labels.copy()
    shuffled["oid"] = [99, 98, 97, 96, 95, 94]
    stars, galaxies = reference_sets(objects, shuffled)
    assert list(stars) == [0, 1, 2]
    assert list(galaxies) == [3, 4, 5]
