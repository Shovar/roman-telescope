import numpy as np
import pandas as pd

from rarezas.star import apply_star_penalty, reference_sets, star_probability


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


def test_penalty_can_be_attached_without_touching_the_score():
    objects, embeddings, labels = _scene()
    p = star_probability(objects, embeddings, labels)
    out = apply_star_penalty(objects, p, penalty=False)
    assert np.allclose(out["score"], objects["score"])
    assert (out.loc[:2, "p_star"] > 0.9).all()


def test_penalty_is_soft_and_never_zeroes_a_score():
    objects, embeddings, labels = _scene()
    p = star_probability(objects, embeddings, labels)
    out = apply_star_penalty(objects, p)
    assert (out["score"] < objects["score"]).all()
    assert (out["score"] > 0).all()
    assert out.loc[:2, "score"].max() < out.loc[3:, "score"].min()


def test_reference_sets_match_by_position_not_oid():
    objects, embeddings, labels = _scene()
    shuffled = labels.copy()
    shuffled["oid"] = [99, 98, 97, 96, 95, 94]
    stars, galaxies = reference_sets(objects, shuffled)
    assert list(stars) == [0, 1, 2]
    assert list(galaxies) == [3, 4, 5]
