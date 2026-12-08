import pandas as pd

from rarezas.filtering import assign_oids


def test_oids_stable_under_input_shuffle():
    base = pd.DataFrame({"x": [100.0, 500.0, 300.0], "y": [200.0, 100.0, 400.0],
                         "npix": [10, 20, 30], "flags": [0, 0, 0], "tile_id": [0, 0, 0]})
    a = assign_oids(base)
    b = assign_oids(base.sample(frac=1, random_state=1))
    pd.testing.assert_frame_equal(a.sort_values("oid").reset_index(drop=True),
                                  b.sort_values("oid").reset_index(drop=True))
    assert list(a.sort_values("oid").y) == [100.0, 200.0, 400.0]
