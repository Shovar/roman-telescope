"""Top-N contact sheet, ranked by group when containment grouping has run."""

from __future__ import annotations

import math
from pathlib import Path

import pandas as pd
from PIL import Image, ImageDraw

from .config import RunPaths
from .tables import read_objects

CELL_W = 120
CELL_H = 130
THUMB = 112
COLUMNS = 5


def _has_display_rank(objects: pd.DataFrame) -> bool:
    return (
        "display_rank" in objects.columns
        and len(objects) > 0
        and bool((objects["display_rank"] > 0).all())
    )


def _selection(objects: pd.DataFrame, top: int) -> list[dict]:
    grouped = (
        "group_id" in objects.columns and bool((objects["group_id"] >= 0).any())
    )
    if not grouped:
        if _has_display_rank(objects):
            rows = objects.sort_values("display_rank").head(top)
        else:
            rows = objects.sort_values(["score", "oid"], ascending=[False, True]).head(top)
        return [
            {
                "oid": int(row.oid),
                "score": float(row.score),
                "best_oid": int(row.oid),
                "group_size": 1,
                "x": float(row.x),
                "y": float(row.y),
                "flags": int(row.flags),
            }
            for row in rows.itertuples(index=False)
        ]

    best = (
        objects.sort_values(["score", "oid"], ascending=[False, True])
        .drop_duplicates("group_id")
        .copy()
    )
    if _has_display_rank(objects):
        best = best.sort_values("display_rank").head(top)
    else:
        score_col = "group_score" if "group_score" in best.columns else "score"
        best = best.sort_values([score_col, "group_id"], ascending=[False, True]).head(top)
    score_col = "group_score" if "group_score" in best.columns else "score"
    return [
        {
            "oid": int(row.group_id),
            "score": float(getattr(row, score_col)),
            "best_oid": int(row.oid),
            "group_size": int(getattr(row, "group_size", 1)),
            "x": float(row.x),
            "y": float(row.y),
            "flags": int(row.flags),
        }
        for row in best.itertuples(index=False)
    ]


def contact_sheet(run: RunPaths, top: int, out: Path) -> Path:
    out = Path(out)
    out.parent.mkdir(parents=True, exist_ok=True)
    objects = read_objects(run)
    selected = _selection(objects, top)

    rows = max(1, math.ceil(len(selected) / COLUMNS))
    sheet = Image.new("RGB", (COLUMNS * CELL_W, rows * CELL_H), (18, 18, 18))
    draw = ImageDraw.Draw(sheet)

    for i, entry in enumerate(selected):
        x = (i % COLUMNS) * CELL_W
        y = (i // COLUMNS) * CELL_H
        png = run.cutouts / f"group_{entry['oid']}.png"
        if not png.exists():
            png = run.cutouts / f"{entry['oid']}.png"
        if not png.exists():
            png = run.cutouts / f"{entry['best_oid']}.png"
        if png.exists():
            thumb = Image.open(png).convert("RGB").resize((THUMB, THUMB), Image.LANCZOS)
        else:
            thumb = Image.new("RGB", (THUMB, THUMB), (0, 0, 0))
        sheet.paste(thumb, (x + 4, y + 4))
        draw.text(
            (x + 4, y + THUMB + 6), f"{entry['oid']}  {entry['score']:.2f}", fill=(255, 255, 0)
        )

    sheet.save(out)
    pd.DataFrame(selected)[
        ["oid", "score", "best_oid", "group_size", "x", "y", "flags"]
    ].to_csv(out.with_suffix(".csv"), index=False)
    return out
