import pandas as pd

from rarezas.regression import evaluate_top


def _labels(rows):
    return pd.DataFrame(rows, columns=["oid", "x", "y", "label"])


def test_ungrouped_precision_and_recall():
    objects = pd.DataFrame(
        {
            "oid": [10, 11, 12],
            "x": [0.0, 10.0, 50.0],
            "y": [0.0, 10.0, 50.0],
            "score": [0.9, 0.8, 0.7],
        }
    )
    labels = _labels(
        [(10, 0.0, 0.0, "interesting"), (11, 10.0, 10.0, "star"), (12, 50.0, 50.0, "noise")]
    )
    result = evaluate_top(objects, labels, top=2)
    assert result["precision_at_top"] == 0.5
    assert result["interesting_in_top"] == 1
    assert result["recall"] == 1.0
    assert result["composition"] == {"interesting": 1, "star": 1}


def test_group_counts_once_and_uses_priority():
    objects = pd.DataFrame(
        {
            "oid": [10, 11, 12],
            "group_id": [10, 10, 12],
            "group_score": [0.9, 0.9, 0.8],
            "x": [0.0, 1.0, 10.0],
            "y": [0.0, 0.0, 10.0],
            "score": [0.7, 0.9, 0.8],
        }
    )
    labels = _labels(
        [(10, 0.0, 0.0, "interesting"), (11, 1.0, 0.0, "fragment"), (12, 10.0, 10.0, "star")]
    )
    result = evaluate_top(objects, labels, top=2)
    assert result["n_groups"] == 2
    assert result["precision_at_top"] == 0.5
    # the fragment shares a group with the interesting object: one row, not two
    assert result["composition"] == {"interesting": 1, "star": 1}
    assert result["recall"] == 1.0


def test_tolerance_and_unmatched():
    objects = pd.DataFrame(
        {"oid": [1, 2], "x": [0.0, 100.0], "y": [0.0, 0.0], "score": [0.9, 0.8]}
    )
    labels = _labels([(1, 20.0, 0.0, "interesting")])
    result = evaluate_top(objects, labels, top=2, tol=5.0)
    assert result["composition"] == {"unmatched": 2}
    assert result["recall"] == 0.0
