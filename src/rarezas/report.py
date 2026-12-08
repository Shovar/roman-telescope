"""Top-N contact sheet."""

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


def contact_sheet(run: RunPaths, top: int, out: Path) -> Path:
    out = Path(out)
    out.parent.mkdir(parents=True, exist_ok=True)
    objects = read_objects(run)
    selected = objects.sort_values(["score", "oid"], ascending=[False, True]).head(top)

    rows = max(1, math.ceil(len(selected) / COLUMNS))
    sheet = Image.new("RGB", (COLUMNS * CELL_W, rows * CELL_H), (18, 18, 18))
    draw = ImageDraw.Draw(sheet)

    for i, row in enumerate(selected.itertuples(index=False)):
        x = (i % COLUMNS) * CELL_W
        y = (i // COLUMNS) * CELL_H
        png = run.cutouts / f"{int(row.oid)}.png"
        if png.exists():
            thumb = Image.open(png).convert("RGB").resize((THUMB, THUMB), Image.LANCZOS)
        else:
            thumb = Image.new("RGB", (THUMB, THUMB), (0, 0, 0))
        sheet.paste(thumb, (x + 4, y + 4))
        draw.text((x + 4, y + THUMB + 6), f"{int(row.oid)}  {row.score:.2f}", fill=(255, 255, 0))

    sheet.save(out)
    csv_path = out.with_suffix(".csv")
    selected[["oid", "score", "x", "y", "flags"]].to_csv(csv_path, index=False)
    return out
