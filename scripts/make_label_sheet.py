"""Build a self-contained labelling sheet for a rank window of a run.

The reviewed 50 rows all come from the very top of the ranking, so a star
classifier calibrated on them has never seen the bulk of the population.
This script renders ~150 objects from the top 200-300 window as one HTML file
with per-object label buttons and a CSV export, so the same objects can be
labelled in their own domain.

Usage:
    uv run python scripts/make_label_sheet.py \
        --run runs/fornax-a6 --rank-from 51 --rank-to 300 --sample 150 \
        --out docs/reviews/fornax-a-top300-labeling.html
"""

from __future__ import annotations

import argparse
import base64
import io
import random
from pathlib import Path

import numpy as np
import pandas as pd
import yaml
from PIL import Image

from rarezas.detect import luminance
from rarezas.imageio import load_rgb

LABELS = [
    ("interesting", "interesante"),
    ("star", "estrella"),
    ("noise", "ruido"),
    ("fragment", "fragmento"),
    ("mundane", "mundano"),
]


def _ranked_groups(objects: pd.DataFrame) -> pd.DataFrame:
    """One row per group, in report order: best member, ranked by group_score."""
    score_col = "group_score" if "group_score" in objects else "score"
    best = (
        objects.sort_values(["score", "oid"], ascending=[False, True])
        .drop_duplicates("group_id")
        .copy()
    )
    best = best.sort_values([score_col, "group_id"], ascending=[False, True])
    best["rank"] = np.arange(1, len(best) + 1)
    return best


def _group_box(objects: pd.DataFrame, group_id: int) -> tuple[float, float, int]:
    members = objects[objects["group_id"] == group_id]
    x0 = float(members["x0"].min())
    y0 = float(members["y0"].min())
    x1 = float((members["x0"] + members["size"]).max())
    y1 = float((members["y0"] + members["size"]).max())
    side = int(np.ceil(max(x1 - x0, y1 - y0) * 1.15)) + 10
    return (x0 + x1) / 2.0, (y0 + y1) / 2.0, max(side, 64)


def _thumb(lum: np.ndarray, cx: float, cy: float, side: int, pixels: int = 150) -> str:
    half = side // 2
    x0, y0 = int(round(cx)) - half, int(round(cy)) - half
    h, w = lum.shape
    canvas = np.zeros((side, side), dtype=float)
    xa, ya = max(0, x0), max(0, y0)
    xb, yb = min(w, x0 + side), min(h, y0 + side)
    if xb > xa and yb > ya:
        canvas[ya - y0 : yb - y0, xa - x0 : xb - x0] = lum[ya:yb, xa:xb]
    lo, hi = np.percentile(canvas, [0.5, 99.7])
    norm = np.clip((canvas - lo) / max(hi - lo, 1e-3), 0, 1)
    img = (np.arcsinh(norm / 0.04) / np.arcsinh(20) * 255).astype(np.uint8)
    out = Image.fromarray(img).resize((pixels, pixels), Image.LANCZOS).convert("RGB")
    buffer = io.BytesIO()
    out.save(buffer, format="JPEG", quality=82)
    return "data:image/jpeg;base64," + base64.b64encode(buffer.getvalue()).decode()


def build(run_dir: Path, rank_from: int, rank_to: int, sample: int, seed: int) -> tuple[str, pd.DataFrame]:
    saved = yaml.safe_load((run_dir / "config.yaml").read_text())
    image = Path(saved["image"]["path"])
    crop = tuple(saved["image"]["crop"]) if saved["image"].get("crop") else None
    lum = luminance(np.asarray(load_rgb(image, crop=crop), dtype=np.uint8))

    objects = pd.read_parquet(run_dir / "objects.parquet")
    ranked = _ranked_groups(objects)
    window = ranked[(ranked["rank"] >= rank_from) & (ranked["rank"] <= rank_to)].copy()

    rng = random.Random(seed)
    picks = sorted(rng.sample(range(len(window)), min(sample, len(window))))
    chosen = window.iloc[picks].reset_index(drop=True)

    cards = []
    rows = []
    for row in chosen.itertuples(index=False):
        gid = int(row.group_id)
        cx, cy, side = _group_box(objects, gid)
        cards.append(
            {
                "oid": gid,
                "rank": int(row.rank),
                "x": round(float(row.x), 2),
                "y": round(float(row.y), 2),
                "group_size": int(row.group_size),
                "img": _thumb(lum, cx, cy, side),
            }
        )
        rows.append(
            {
                "oid": gid,
                "rank": int(row.rank),
                "x": round(float(row.x), 2),
                "y": round(float(row.y), 2),
                "group_size": int(row.group_size),
                "label": "",
                "note": "",
            }
        )
    return _html(cards), pd.DataFrame(rows)


def _html(cards: list[dict]) -> str:
    buttons = "\n".join(
        f'<button data-label="{key}">{text}</button>' for key, text in LABELS
    )
    cells = []
    for card in cards:
        cells.append(
            f"""
      <article class="card" data-oid="{card['oid']}" data-rank="{card['rank']}"
               data-x="{card['x']}" data-y="{card['y']}">
        <img src="{card['img']}" alt="oid {card['oid']}" loading="lazy">
        <header><b>#{card['rank']}</b> oid {card['oid']}
          {'· grupo ' + str(card['group_size']) if card['group_size'] > 1 else ''}</header>
        <div class="buttons">{buttons}</div>
      </article>"""
        )
    return f"""<!doctype html>
<html lang="es"><head><meta charset="utf-8">
<title>Etiquetado top {cards[0]['rank']}–{cards[-1]['rank']}</title>
<style>
  body {{ background:#111; color:#eee; font:13px system-ui,sans-serif; margin:16px; }}
  h1 {{ font-size:16px; font-weight:600; }}
  .grid {{ display:grid; grid-template-columns:repeat(auto-fill,minmax(170px,1fr)); gap:10px; }}
  .card {{ background:#1b1b1b; border:1px solid #333; border-radius:6px; padding:6px; }}
  .card img {{ width:100%; display:block; border-radius:4px; }}
  .card header {{ font-size:11px; color:#aaa; margin:5px 0; }}
  .buttons {{ display:flex; flex-wrap:wrap; gap:3px; }}
  .buttons button {{ font-size:10px; padding:3px 5px; border:1px solid #444; background:#262626;
                     color:#ddd; border-radius:3px; cursor:pointer; }}
  .buttons button.on {{ background:#2f6d4f; border-color:#49a97a; color:#fff; }}
  .card[data-label="star"] {{ border-color:#8a7a2a; }}
  .card[data-label="noise"] {{ border-color:#6a4a8a; }}
  .card[data-label="interesting"] {{ border-color:#3b7; }}
  .bar {{ position:sticky; bottom:0; background:#111; padding:10px 0; border-top:1px solid #333; }}
  textarea {{ width:100%; height:90px; background:#1b1b1b; color:#ccc; border:1px solid #333;
              font:11px monospace; }}
  .counts {{ margin:6px 0; color:#9c9; }}
  button.action {{ padding:6px 10px; background:#2c5; border:0; border-radius:4px; cursor:pointer; }}
</style></head><body>
<h1>Etiquetado de objetos en su propio rango (top {cards[0]['rank']}–{cards[-1]['rank']})</h1>
<p>Pulsa una etiqueta por objeto. Se guarda en el navegador; exporta el CSV al terminar.
Criterio: <b>interesante</b> = morfología rara real; <b>estrella</b> = fuente puntual con picos/halo;
<b>ruido</b> = mancha de JPEG sin estructura; <b>fragmento</b> = parte de un objeto mayor;
<b>mundano</b> = galaxia normal.</p>
<div class="grid">{''.join(cells)}</div>
<div class="bar">
  <div class="counts" id="counts"></div>
  <textarea id="csv" readonly></textarea>
  <button class="action" id="download">Descargar CSV</button>
  <button class="action" id="reset">Borrar todo</button>
</div>
<script>
const cards = [...document.querySelectorAll('.card')].map(c => ({{
  oid: c.dataset.oid, rank: c.dataset.rank, x: c.dataset.x, y: c.dataset.y
}}));
const KEY = 'labels-{cards[0]['rank']}-{cards[-1]['rank']}';
let state = JSON.parse(localStorage.getItem(KEY) || '{{}}');

function render() {{
  let counts = {{}};
  document.querySelectorAll('.card').forEach(card => {{
    const oid = card.dataset.oid;
    const label = state[oid] || '';
    card.dataset.label = label;
    if (label) counts[label] = (counts[label] || 0) + 1;
    card.querySelectorAll('button').forEach(b =>
      b.classList.toggle('on', b.dataset.label === label));
  }});
  document.getElementById('counts').textContent =
    Object.entries(counts).map(([k, v]) => `${{k}}: ${{v}}`).join('   ') +
    `   total: ${{Object.keys(state).length}}/${{cards.length}}`;
  const lines = ['oid,rank,x,y,label'];
  cards.forEach(c => lines.push([c.oid, c.rank, c.x, c.y, state[c.oid] || ''].join(',')));
  document.getElementById('csv').value = lines.join('\\n');
}}

document.querySelectorAll('.card').forEach(card => {{
  card.querySelectorAll('button').forEach(btn => {{
    btn.onclick = () => {{
      const oid = card.dataset.oid;
      state[oid] = state[oid] === btn.dataset.label ? undefined : btn.dataset.label;
      if (!state[oid]) delete state[oid];
      localStorage.setItem(KEY, JSON.stringify(state));
      render();
    }};
  }});
}});
document.getElementById('download').onclick = () => {{
  const blob = new Blob([document.getElementById('csv').value], {{type: 'text/csv'}});
  const a = document.createElement('a');
  a.href = URL.createObjectURL(blob);
  a.download = 'fornax-a-top300-labels.csv';
  a.click();
}};
document.getElementById('reset').onclick = () => {{
  if (confirm('¿Borrar todas las etiquetas?')) {{
    state = {{}}; localStorage.removeItem(KEY); render();
  }}
}};
render();
</script></body></html>"""


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="hoja de etiquetado HTML autocontenida")
    parser.add_argument("--run", default="runs/fornax-a6")
    parser.add_argument("--rank-from", type=int, default=51)
    parser.add_argument("--rank-to", type=int, default=300)
    parser.add_argument("--sample", type=int, default=150)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--out", default="docs/reviews/fornax-a-top300-labeling.html")
    parser.add_argument("--template", default="docs/reviews/fornax-a-top300-labels.csv")
    args = parser.parse_args(argv)

    html, template = build(
        Path(args.run), args.rank_from, args.rank_to, args.sample, args.seed
    )
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(html)
    template.to_csv(args.template, index=False)
    print(f"hoja: {out} ({out.stat().st_size / 1e6:.1f} MB)")
    print(f"plantilla CSV: {args.template} ({len(template)} objetos)")
    return 0


if __name__ == "__main__":  # pragma: no cover
    raise SystemExit(main())
