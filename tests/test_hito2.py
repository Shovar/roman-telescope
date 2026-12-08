import numpy as np

from rarezas.tables import read_parquet


def test_hito2_all_injected_once(synthetic_run, synthetic_scene):
    objs = read_parquet(synthetic_run.objects)

    # Every injected object leaves at least one detection inside its footprint.
    for inj in synthetic_scene.objects:
        dist2 = (objs.x - inj.x) ** 2 + (objs.y - inj.y) ** 2
        assert (dist2 <= (inj.radius + 8.0) ** 2).sum() >= 1, inj.kind

    # Dedupe: no two surviving detections are closer than 3 px, so every object
    # that crossed a tile boundary is represented exactly once.
    dist = np.hypot(objs.x.values[:, None] - objs.x.values[None, :],
                    objs.y.values[:, None] - objs.y.values[None, :])
    assert (dist[~np.eye(len(objs), dtype=bool)] >= 3).all()
    assert objs.duplicated(subset=["x", "y"]).sum() == 0
    assert not ((objs.x < 8) | (objs.y < 8) |
                (objs.x > 2992) | (objs.y > 2992)).any()
