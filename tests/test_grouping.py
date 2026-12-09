import numpy as np
import pandas as pd

from rarezas.grouping import add_group_scores, containment_groups


def _objects(rows):
    return pd.DataFrame(
        rows,
        columns=["oid", "x", "y", "npix", "kron_radius", "a", "b", "theta"],
    )


def test_containment_merges_fragments_but_not_nearby_pairs():
    objs = _objects(
        [
            (0, 0.0, 0.0, 1000, 20.0, 20.0, 15.0, 0.0),
            (1, 10.0, 0.0, 100, 3.0, 3.0, 3.0, 0.0),
            (2, 60.0, 0.0, 100, 3.0, 3.0, 3.0, 0.0),
            (3, 100.0, 0.0, 100, 3.0, 3.0, 3.0, 0.0),
        ]
    )
    out = containment_groups(objs, scale=2.5).set_index("oid")
    assert out.loc[1, "child_of"] == 0
    assert out.loc[1, "group_id"] == 0
    assert out.loc[2, "child_of"] == -1
    assert out.loc[2, "group_id"] == 2
    assert out.loc[0, "group_size"] == 2


def test_chain_resolves_to_outermost_host():
    objs = _objects(
        [
            (0, 0.0, 0.0, 1000, 20.0, 20.0, 15.0, 0.0),
            (1, 10.0, 0.0, 100, 3.0, 3.0, 2.0, 0.0),
            (2, 11.0, 1.0, 10, 1.0, 1.0, 1.0, 0.0),
        ]
    )
    out = containment_groups(objs, scale=2.5).set_index("oid")
    # 2 is inside both 1 and 0; the largest host wins.
    assert out.loc[2, "child_of"] == 0
    assert out.loc[2, "group_id"] == 0
    assert out.loc[0, "group_size"] == 3


def test_ellipse_rotation_matters():
    objs = _objects(
        [
            (0, 0.0, 0.0, 1000, 20.0, 20.0, 2.0, np.pi / 2),
            (1, 10.0, 0.0, 100, 1.0, 1.0, 1.0, 0.0),
            (2, 0.0, 10.0, 100, 1.0, 1.0, 1.0, 0.0),
        ]
    )
    out = containment_groups(objs, scale=2.5).set_index("oid")
    assert out.loc[1, "child_of"] == -1  # along the minor axis (5 px)
    assert out.loc[2, "child_of"] == 0  # along the major axis (50 px)


def test_group_score_uses_best_member():
    df = pd.DataFrame(
        {
            "oid": [0, 1, 2],
            "group_id": [0, 0, 2],
            "score": [0.2, 0.9, 0.5],
        }
    )
    out = add_group_scores(df).set_index("oid")
    assert out.loc[0, "group_score"] == out.loc[1, "group_score"] == 0.9
    assert out.loc[0, "group_best"] == 1
    assert out.loc[2, "group_score"] == 0.5
    assert out.loc[2, "group_best"] == 2
