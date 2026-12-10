"""Regression harness for a reviewed top-N list.

Reviewed labels are matched by position, never by ``oid``: oids are reassigned
whenever detection changes, so a label must survive a new run as long as the
object is still found within ``tol`` pixels.

Labels are observable categories, not a single "interesting" verdict.  A row
may combine several with ``+`` (``canto + interaccion-posible``), and
``positivo_raro`` is the binary used for ranking metrics.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

from .config import load_run
from .tables import read_parquet

CATEGORIES = frozenset(
    {
        "canto",
        "canto-warp",
        "lane-polvo",
        "interaccion",
        "interaccion-posible",
        "vecina",
        "irregular",
        "espiral",
        "espiral-barra",
        "compacta",
        "eliptica",
        "anillo",
        "anillo-posible",
        "difusa",
        "interesante",
        "estrella",
        "ruido",
        "duplicado",
    }
)

# Categories that make an object rare enough to report.
POSITIVE_CATEGORIES = frozenset(
    {
        "canto",
        "canto-warp",
        "lane-polvo",
        "interaccion",
        "interaccion-posible",
        "irregular",
        "espiral",
        "espiral-barra",
        "compacta",
        "anillo",
        "anillo-posible",
        "interesante",
    }
)


def label_tokens(label: str) -> list[str]:
    return [token.strip() for token in str(label).split("+") if token.strip()]


def primary_label(label: str) -> str:
    tokens = label_tokens(label)
    return tokens[0] if tokens else "sin-etiqueta"


def is_positive(label: str) -> bool:
    return any(token in POSITIVE_CATEGORIES for token in label_tokens(label))


def load_labels(path: Path) -> pd.DataFrame:
    labels = pd.read_csv(path)
    missing = {"oid", "x", "y", "label", "positivo_raro"} - set(labels.columns)
    if missing:
        raise ValueError(f"faltan columnas en {path}: {sorted(missing)}")
    unknown = {
        token
        for label in labels["label"]
        for token in label_tokens(label)
        if token not in CATEGORIES
    }
    if unknown:
        raise ValueError(f"categorías desconocidas: {sorted(unknown)}")
    values = set(labels["positivo_raro"].dropna().astype(int))
    if not values <= {0, 1}:
        raise ValueError("positivo_raro debe ser 0 o 1")
    return labels


def _has_display_rank(objects: pd.DataFrame) -> bool:
    return (
        "display_rank" in objects.columns
        and len(objects) > 0
        and bool((objects["display_rank"] > 0).all())
    )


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
    if _has_display_rank(objects):
        rows.sort(key=lambda item: float(item[2]["display_rank"].min()))
    else:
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

    positives = labels["positivo_raro"].to_numpy(dtype=int) == 1
    group_labels: list[str] = []
    group_positive: list[bool] = []
    for index in range(len(selected)):
        hits = np.where((owner == index) & matched)[0]
        if len(hits) == 0:
            group_labels.append("unmatched")
            group_positive.append(False)
            continue
        positive_hits = [i for i in hits if positives[i]]
        chosen = positive_hits[0] if positive_hits else hits[0]
        group_labels.append(primary_label(labels["label"].iloc[chosen]))
        group_positive.append(bool(positive_hits))

    recall_hits = [int(labels.loc[i, "oid"]) for i in np.where(positives & matched)[0]]
    counts = pd.Series(group_labels).value_counts().to_dict()
    return {
        "n_groups": len(selected),
        "top": top,
        "tol": tol,
        "precision_at_top": sum(group_positive) / max(1, len(selected)),
        "positives_in_top": int(sum(group_positive)),
        "positives_total": int(positives.sum()),
        "recall": len(recall_hits) / max(1, int(positives.sum())),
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
        f"({result['positives_in_top']} raros), "
        f"recall={result['recall']:.2f} "
        f"({len(result['recall_oids'])}/{result['positives_total']})"
    )
    print(f"composición: {composition}")
    print(f"raros encontrados: {result['recall_oids']}")
    return 0


if __name__ == "__main__":  # pragma: no cover
    raise SystemExit(main())
