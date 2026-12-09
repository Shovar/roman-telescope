"""Regression harness for a reviewed top-N list.

Reviewed labels are matched by position, never by ``oid``: oids are reassigned
whenever detection changes, so a label must survive a new run as long as the
object is still found within ``tol`` pixels.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

from .config import load_run
from .tables import read_parquet

LABEL_PRIORITY = ("interesting", "mundane", "fragment", "star", "noise")


def load_labels(path: Path) -> pd.DataFrame:
    labels = pd.read_csv(path)
    missing = {"oid", "x", "y", "label"} - set(labels.columns)
    if missing:
        raise ValueError(f"faltan columnas en {path}: {sorted(missing)}")
    unknown = set(labels["label"]) - set(LABEL_PRIORITY)
    if unknown:
        raise ValueError(f"etiquetas desconocidas: {sorted(unknown)}")
    return labels


def _ranked_groups(objects: pd.DataFrame) -> list[tuple[int, float, pd.DataFrame]]:
    """One entry per ranked unit: the group if grouped, else each object."""
    if "group_id" in objects.columns and (objects["group_id"] >= 0).all():
        score_col = "group_score" if "group_score" in objects.columns else "score"
        rows = [
            (int(gid), float(group[score_col].max()), group)
            for gid, group in objects.groupby("group_id", sort=False)
        ]
    else:
        rows = [
            (int(row.oid), float(row.score), objects.loc[[idx]])
            for idx, row in objects.iterrows()
        ]
    rows.sort(key=lambda item: -item[1])
    return rows


def _min_distance(group: pd.DataFrame, labels: pd.DataFrame) -> np.ndarray:
    gx = group["x"].to_numpy(dtype=float)
    gy = group["y"].to_numpy(dtype=float)
    lx = labels["x"].to_numpy(dtype=float)[:, None]
    ly = labels["y"].to_numpy(dtype=float)[:, None]
    return np.sqrt(((lx - gx[None, :]) ** 2 + (ly - gy[None, :]) ** 2).min(axis=1))


def evaluate_top(
    objects: pd.DataFrame,
    labels: pd.DataFrame,
    top: int = 50,
    tol: float = 5.0,
) -> dict:
    ranked = _ranked_groups(objects)
    selected = ranked[:top]

    distance = np.full(len(labels), np.inf)
    owner = np.full(len(labels), -1)
    for index, (_, _, members) in enumerate(selected):
        current = _min_distance(members, labels)
        closer = current < distance
        distance[closer] = current[closer]
        owner[closer] = index
    matched = distance <= tol

    group_labels: list[str] = []
    for index in range(len(selected)):
        hits = np.where((owner == index) & matched)[0]
        if len(hits) == 0:
            group_labels.append("unmatched")
            continue
        present = {labels["label"].iloc[i] for i in hits}
        group_labels.append(min(present, key=LABEL_PRIORITY.index))

    interesting = labels.index[labels["label"] == "interesting"]
    recall_hits = [int(labels.loc[i, "oid"]) for i in interesting if matched[i]]
    counts = pd.Series(group_labels).value_counts().to_dict()
    return {
        "n_groups": len(selected),
        "top": top,
        "tol": tol,
        "precision_at_top": counts.get("interesting", 0) / max(1, len(selected)),
        "interesting_in_top": counts.get("interesting", 0),
        "interesting_total": len(interesting),
        "recall": len(recall_hits) / max(1, len(interesting)),
        "recall_oids": recall_hits,
        "composition": counts,
        "group_labels": group_labels,
        "scores": [round(score, 5) for _, score, _ in selected],
    }


def evaluate_run(
    run_dir: Path,
    labels_path: Path,
    top: int = 50,
    tol: float = 5.0,
) -> dict:
    return evaluate_top(
        read_parquet(load_run(Path(run_dir)).objects),
        load_labels(labels_path),
        top=top,
        tol=tol,
    )


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="evalúa un top-N contra las etiquetas revisadas")
    parser.add_argument("--run", required=True)
    parser.add_argument("--labels", default="docs/reviews/fornax-a-labels.csv")
    parser.add_argument("--top", type=int, default=50)
    parser.add_argument("--tol", type=float, default=5.0)
    parser.add_argument("--json", action="store_true")
    args = parser.parse_args(argv)

    result = evaluate_run(Path(args.run), Path(args.labels), top=args.top, tol=args.tol)
    if args.json:
        print(json.dumps(result, indent=2, default=str))
        return 0
    composition = " ".join(f"{k}={v}" for k, v in sorted(result["composition"].items()))
    print(
        f"top{result['top']}: precisión={result['precision_at_top']:.2f} "
        f"({result['interesting_in_top']} interesantes), "
        f"recall={result['recall']:.2f} "
        f"({len(result['recall_oids'])}/{result['interesting_total']})"
    )
    print(f"composición: {composition}")
    print(f"interesantes encontrados: {result['recall_oids']}")
    return 0


if __name__ == "__main__":  # pragma: no cover
    raise SystemExit(main())
