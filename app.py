"""Streamlit app: ranking, object detail, gallery and NL search."""

from __future__ import annotations

import base64
import io
import math
import os
from pathlib import Path

import numpy as np
import pandas as pd
import streamlit as st
import yaml
from PIL import Image, ImageDraw

from rarezas.config import load_config, load_run, load_vocab
from rarezas.cutout import cutout_side
from rarezas.imageio import load_rgb
from rarezas.llm.base import FilterError, ProviderError, QueryError
from rarezas.llm.catalog import list_models
from rarezas.llm.execute import execute
from rarezas.llm.query import QueryResult, answer
from rarezas.llm.registry import make_provider
from rarezas.llm.schema import ORDER_BY_VALUES, describe, parse_filter
from rarezas.tables import SchemaError
from rarezas.zoobot import FEATURES, load_embeddings, read_classified_objects

REPO = Path(__file__).resolve().parent
RUNS_DIR = REPO / "runs"
PROVIDERS = ("openai_compat", "opencode")
LABEL_CHOICES = (
    ("interesante", "Interesting"),
    ("estrella", "Star"),
    ("ruido", "Noise"),
    ("duplicado", "Duplicate"),
)
COLOR_THRESHOLD = 0.05
COLOR_CHOICES = {"Any": None, "Red": "rojo", "Blue": "azul", "White": "blanco"}

TIPO_CHOICES = {"Galaxy": "galaxia", "Star": "estrella"}
FORMA_CHOICES = {
    "Round": "redonda",
    "Elongated": "alargada",
    "Very elongated": "muy_alargada",
    "Asymmetric": "asimetrica",
    "Compact": "compacta",
    "Diffuse": "difusa",
    "Smooth": "suave",
}


def _mtime(path) -> float:
    try:
        return float(Path(path).stat().st_mtime)
    except OSError:
        return 0.0


def _stamp(run) -> str:
    """Cache key from the files a view depends on, not just the run id."""
    parts = [
        _mtime(run.objects), _mtime(run.config), _mtime(run.preview),
        _mtime(run.root / "morphology.parquet"),
    ]
    try:
        saved = yaml.safe_load(Path(run.config).read_text()) or {}
        source = saved.get("image", {}).get("path")
        parts.append(_mtime(source) if source else 0.0)
    except (OSError, yaml.YAMLError):
        parts.append(0.0)
    return "|".join(f"{value:.3f}" for value in parts)


@st.cache_data(ttl=5, show_spinner=False)
def discover_runs(root: Path) -> list[str]:
    """Run ids under ``root`` that have a config.yaml."""
    root = Path(root)
    if not root.is_dir():
        return []
    return sorted(
        path.name for path in root.iterdir() if (path / "config.yaml").is_file()
    )


def marker_color(score: float) -> tuple[int, int, int]:
    """Ramp from blue (rare) to yellow (common)."""
    t = min(max(float(score), 0.0), 1.0)
    low, high = (40, 80, 200), (255, 210, 40)
    return tuple(int(round(a + (b - a) * t)) for a, b in zip(low, high))


def marker_radius(area: float, area_max: float | None = None) -> int:
    """Bounded marker radius, relative to the largest area in the run."""
    top = float(area_max) if area_max and area_max > 0 else 1.0
    radius = 2 + 10 * (max(float(area), 0.0) / top) ** 0.5
    return int(max(1, min(12, round(radius))))


@st.cache_data(show_spinner=False)
def _load_objects_cached(root: str, stamp: str) -> pd.DataFrame:
    return read_classified_objects(load_run(Path(root)))


def load_objects(run) -> pd.DataFrame:
    """Object table; a stale schema raises the pipeline hint."""
    return _load_objects_cached(str(run.root), _stamp(run))


def save_label(run, row, label: str) -> Path:
    """Append or replace a reviewed label in ``runs/<id>/labels.csv``.

    star.py matches labels by position (oids drift), so a new label for the
    same object replaces the old row within 3 px instead of duplicating it.
    """
    path = Path(run.root) / "labels.csv"
    columns = ["x", "y", "label"]
    if path.exists():
        labels = pd.read_csv(path)
        if not set(columns) <= set(labels.columns):
            labels = pd.DataFrame(columns=columns)
    else:
        labels = pd.DataFrame(columns=columns)
    if len(labels):
        d2 = (
            (labels["x"].astype(float) - float(row["x"])) ** 2
            + (labels["y"].astype(float) - float(row["y"])) ** 2
        )
        labels = labels[d2 > 9.0]
    labels = pd.concat(
        [
            labels,
            pd.DataFrame(
                [{"x": float(row["x"]), "y": float(row["y"]), "label": label}]
            ),
        ],
        ignore_index=True,
    )
    labels.to_csv(path, index=False)
    return path


def _presentation_order(rows: pd.DataFrame) -> pd.DataFrame:
    """Order by the confidence of the primary morphology response."""
    if "score" in rows.columns and len(rows):
        return rows.sort_values(["score", "oid"], ascending=[False, True], kind="mergesort")
    return rows


@st.cache_data(show_spinner=False)
def _image_meta(root: str, stamp: str) -> tuple[int, int, str | None]:
    saved = yaml.safe_load(Path(root, "config.yaml").read_text()) or {}
    image = saved.get("image", {})
    width = int(image.get("width") or 0)
    height = int(image.get("height") or 0)
    return width, height, image.get("path")


@st.cache_data(show_spinner=False)
def _detail_image_cached(root: str, oid: int, stamp: str) -> tuple[Image.Image, bool]:
    """Full-resolution crop, or the saved 96x96 cutout as a fallback."""
    run = load_run(Path(root))
    objects = load_objects(run)
    selected = objects[objects["oid"] == int(oid)]
    if selected.empty:
        raise KeyError(f"object {oid} does not exist")
    row = selected.iloc[0]
    _, _, path = _image_meta(root, stamp)
    saved = yaml.safe_load(Path(run.config).read_text()) or {}
    side = cutout_side(row["kron_radius"], saved, area=row["area"])
    x, y = float(row["x"]), float(row["y"])
    if path and Path(path).exists():
        try:
            crop = saved.get("image", {}).get("crop")
            img = load_rgb(Path(path), tuple(crop) if crop else None)
            left = round(x - side / 2)
            top = round(y - side / 2)
            return img.crop((left, top, left + side, top + side)), True
        except OSError:
            pass
    cutout = Path(run.cutouts) / f"{int(oid)}.png"
    if cutout.exists():
        with Image.open(cutout) as img:
            return img.convert("RGB"), False
    raise FileNotFoundError(f"no image available for object {oid}")


def detail_image(run, oid: int) -> tuple[Image.Image, bool]:
    return _detail_image_cached(str(run.root), int(oid), _stamp(run))


def object_bounds(row, cfg: dict) -> tuple[float, float, float, float]:
    """Footprint bbox ``(x0, y0, x1, y1)`` of a detection in image pixels.

    Detection stores the real SEP bounds, so marking them keeps the box on the
    object.  Rows without those columns fall back to the centred cutout box.
    """
    raw = [getattr(row, name, None) for name in ("x0", "y0", "size")]
    try:
        x0, y0, size = (float(value) for value in raw)
    except (TypeError, ValueError):
        x0 = y0 = size = float("nan")
    if size > 0 and math.isfinite(x0) and math.isfinite(y0) and math.isfinite(size):
        return x0, y0, x0 + size, y0 + size
    side = cutout_side(row.kron_radius, cfg, area=row.area)
    return row.x - side / 2, row.y - side / 2, row.x + side / 2, row.y + side / 2


@st.cache_data(show_spinner=False)
def _annotated_preview_cached(
    root: str, boxes: tuple[tuple[float, float, float, float], ...],
    original: bool, stamp: str,
) -> Image.Image:
    run = load_run(Path(root))
    width, height, path = _image_meta(root, stamp)
    saved = yaml.safe_load(Path(run.config).read_text()) or {}
    if original:
        if not path or not Path(path).exists():
            raise FileNotFoundError("The original image is no longer available.")
        crop = saved.get("image", {}).get("crop")
        image = load_rgb(Path(path), tuple(crop) if crop else None)
    else:
        with Image.open(run.preview) as preview:
            image = preview.convert("RGB")
    sx = image.width / width if width else 1.0
    sy = image.height / height if height else 1.0
    draw = ImageDraw.Draw(image)
    for x0, y0, x1, y1 in boxes:
        if x1 <= 0 or y1 <= 0 or x0 >= width or y0 >= height:
            continue
        # Clamp to the canvas: a box centred on an object near the frame used
        # to spill out and paint a line over the image border.
        left = min(max(round(x0 * sx), 0), image.width - 1)
        top = min(max(round(y0 * sy), 0), image.height - 1)
        right = min(max(round(x1 * sx), left), image.width - 1)
        bottom = min(max(round(y1 * sy), top), image.height - 1)
        draw.rectangle(
            (left, top, right, bottom),
            outline=(255, 215, 0), width=max(2, round(image.width / 400)),
        )
    return image


def annotated_preview(
    run, rows: pd.DataFrame, *, original: bool = False
) -> Image.Image:
    saved = yaml.safe_load(Path(run.config).read_text()) or {}
    boxes = tuple(
        tuple(round(float(value), 3) for value in object_bounds(row, saved))
        for row in rows.itertuples()
    )
    return _annotated_preview_cached(str(run.root), boxes, bool(original), _stamp(run))


def describe_characteristics(row: pd.Series, vocab: dict) -> str:
    parts = []
    morphology = row.get("morphology")
    if morphology in FEATURES:
        parts.append(f"{FEATURES[morphology]} ({float(row['score']):.0%})")
    for field, label, suffix in (
        ("ellipticity", "Ellipticity", ""),
        ("A", "asymmetry", ""),
        ("color_index", "color index", ""),
        ("area", "detected area", " pixels"),
    ):
        value = row.get(field)
        if value is not None and pd.notna(value) and math.isfinite(float(value)):
            text = f"{label}: {float(value):.2f}{suffix}"
            if field == "ellipticity" and value >= vocab["alargada"]["ellipticity_min"]:
                text += " (elongated)"
            elif field == "A" and value >= vocab["asimetrica"]["A_min"]:
                text += " (asymmetric)"
            parts.append(text)
    p_star = row.get("p_star")
    if p_star is not None and pd.notna(p_star) and math.isfinite(float(p_star)):
        parts.append(f"p(star): {float(p_star):.2f}")
    return "; ".join(parts) if parts else "Measurements unavailable"


def _apply_filter(filt: dict, objects, embeddings, cfg, attempts: int = 0) -> QueryResult:
    """Execute a filter directly (no model) and package it like a search."""
    rows = execute(filt, objects, embeddings, cfg)
    return QueryResult(describe(filt), filt, rows, attempts, None, source="manual")


def _execute_with_sidebar(filt, manual, objects, embeddings, cfg, vocab) -> pd.DataFrame:
    combined = dict(filt)
    for key, value in parse_filter(manual, vocab).items():
        if key == "feature" and key in combined and combined[key] != value:
            raise FilterError("only one Zoobot feature can be selected")
        if key in combined and key.endswith("_min"):
            combined[key] = max(combined[key], value)
        elif key in combined and key.endswith("_max"):
            combined[key] = min(combined[key], value)
        else:
            combined[key] = value
    return execute(parse_filter(combined, vocab), objects, embeddings, cfg)


def _direct_search(filt: dict, root, objects, embeddings, cfg) -> None:
    result = _apply_filter(filt, objects, embeddings, cfg)
    st.session_state["search_result"] = result
    st.session_state.pop("search_error", None)
    st.session_state["search_run"] = str(root.resolve())
    st.session_state["results_page"] = 1


@st.cache_data(ttl=300)
def _models(provider_name: str, signature: str) -> list[str]:
    """Available model ids; ``signature`` invalidates the cache on config edits."""
    return list_models(provider_name, load_config())


def _model_signature(cfg: dict) -> str:
    llm = cfg.get("llm", {})
    return f"{llm.get('base_url', '')}|{llm.get('binary', '')}|{llm.get('model', '')}"


def _show_zoomable(image: Image.Image) -> None:
    """Map viewer: wheel zooms at the cursor, dragging pans, no zoom bar."""
    buffer = io.BytesIO()
    image.save(buffer, format="JPEG", quality=95)
    encoded = base64.b64encode(buffer.getvalue()).decode("ascii")
    st.iframe(
        f"""
        <style>
          #viewport {{
            position: relative; height: 600px; overflow: hidden;
            background: #111; cursor: grab; touch-action: none; border-radius: 4px;
          }}
          #viewport.dragging {{ cursor: grabbing; }}
          #image {{
            position: absolute; left: 0; top: 0; max-width: none;
            transform-origin: 0 0; user-select: none; -webkit-user-drag: none;
          }}
        </style>
        <div id="viewport">
          <img id="image" alt="Astronomical image with boxes around the displayed objects"
               draggable="false" src="data:image/jpeg;base64,{encoded}">
        </div>
        <div style="font:12px sans-serif;color:#888;margin-top:4px">
          Mouse wheel to zoom · drag to pan ·
          double-click to reset
        </div>
        <script>
          const viewport = document.getElementById('viewport');
          const image = document.getElementById('image');
          const MAX_SCALE = 8;
          let scale = 1, x = 0, y = 0, baseW = 1, baseH = 1, drag = null;

          function clamp(value, low, high) {{
            return Math.min(Math.max(value, low), high);
          }}

          function render() {{
            image.style.transform =
              'translate(' + x + 'px,' + y + 'px) scale(' + scale + ')';
          }}

          function clampPan() {{
            const vw = viewport.clientWidth, vh = viewport.clientHeight;
            const w = baseW * scale, h = baseH * scale;
            x = w <= vw ? (vw - w) / 2 : clamp(x, vw - w, 0);
            y = h <= vh ? (vh - h) / 2 : clamp(y, vh - h, 0);
          }}

          function fit() {{
            const vw = viewport.clientWidth, vh = viewport.clientHeight;
            const base = Math.min(vw / image.naturalWidth, vh / image.naturalHeight);
            baseW = image.naturalWidth * base;
            baseH = image.naturalHeight * base;
            image.style.width = baseW + 'px';
            image.style.height = baseH + 'px';
            scale = 1;
            x = (vw - baseW) / 2;
            y = (vh - baseH) / 2;
            render();
          }}

          viewport.addEventListener('wheel', (event) => {{
            event.preventDefault();
            const rect = viewport.getBoundingClientRect();
            const px = event.clientX - rect.left;
            const py = event.clientY - rect.top;
            const next = clamp(scale * Math.exp(-event.deltaY * 0.0015), 1, MAX_SCALE);
            const ratio = next / scale;
            // Keep the pixel under the cursor anchored while zooming.
            x = px - (px - x) * ratio;
            y = py - (py - y) * ratio;
            scale = next;
            clampPan();
            render();
          }}, {{ passive: false }});

          viewport.addEventListener('pointerdown', (event) => {{
            event.preventDefault();
            drag = {{ id: event.pointerId, px: event.clientX, py: event.clientY, x, y }};
            viewport.setPointerCapture(event.pointerId);
            viewport.classList.add('dragging');
          }});

          viewport.addEventListener('pointermove', (event) => {{
            if (!drag || event.pointerId !== drag.id) return;
            x = drag.x + event.clientX - drag.px;
            y = drag.y + event.clientY - drag.py;
            clampPan();
            render();
          }});

          function endDrag(event) {{
            if (!drag || event.pointerId !== drag.id) return;
            drag = null;
            viewport.classList.remove('dragging');
          }}

          viewport.addEventListener('pointerup', endDrag);
          viewport.addEventListener('pointercancel', endDrag);
          viewport.addEventListener('dblclick', fit);

          if (image.complete && image.naturalWidth) fit();
          else image.addEventListener('load', fit, {{ once: true }});
        </script>
        """,
        height=650,
        alt="Zoomable view of the image with the detected objects",
    )


def _num(value, default: float) -> float:
    try:
        number = float(value)
    except (TypeError, ValueError):
        return default
    return number if math.isfinite(number) else default


def _filter_editor(
    run, result, objects: pd.DataFrame, embeddings, cfg: dict, vocab: dict
) -> None:
    """Editable controls for the interpreted filter; re-executes without a model."""
    filt = dict(result.filt)
    if "similar_to" in filt:
        st.caption("Similar objects are sorted by distance; the other controls filter.")
    with st.expander("Adjust the filter without a model"):
        with st.form("edit_filter"):
            limit = st.number_input(
                "Maximum objects", min_value=1, max_value=200,
                value=int(min(_num(filt.get("limit"), 20), 200)), step=1,
            )
            order = st.selectbox(
                "Sort by", [value for value in ORDER_BY_VALUES if value != "interest"],
                index=[value for value in ORDER_BY_VALUES if value != "interest"].index(
                    filt.get("order_by", "score")
                ),
            )
            color_label = st.selectbox(
                "Color", list(COLOR_CHOICES),
                index=next(
                    (
                        position
                        for position, value in enumerate(COLOR_CHOICES.values())
                        if value == filt.get("color")
                    ),
                    0,
                ),
            )
            ell = st.slider(
                "Minimum ellipticity", 0.0, 1.0,
                value=min(_num(filt.get("ellipticity_min"), 0.0), 1.0), step=0.05,
            )
            score = st.slider(
                "Minimum primary class confidence", 0.0, 1.0,
                value=min(_num(filt.get("score_min"), 0.0), 1.0), step=0.01,
            )
            area = st.number_input(
                "Minimum area (px)", min_value=0.0,
                value=_num(filt.get("area_min"), 0.0), step=10.0,
            )
            applied = st.form_submit_button("Apply filter")
        if not applied:
            return
        edited: dict = {"order_by": order, "limit": int(limit)}
        if color_label != "Any":
            edited["color"] = COLOR_CHOICES[color_label]
        if ell > 0:
            edited["ellipticity_min"] = float(ell)
        if score > 0:
            edited["score_min"] = float(score)
        if area > 0:
            edited["area_min"] = float(area)
        for key in ("similar_to", "max_distance", "region", "feature", "feature_min"):
            if key in filt:
                edited[key] = filt[key]
        try:
            direct = parse_filter(edited, vocab)
            _direct_search(direct, run.root, objects, embeddings, cfg)
        except FilterError as exc:
            st.error(str(exc))
            return
        st.rerun()


def _show_detail(run, objects: pd.DataFrame, oid: int) -> None:
    selected = objects[objects["oid"] == int(oid)]
    if selected.empty:
        return
    row = selected.iloc[0]
    st.subheader(f"Object {oid}")
    try:
        img, original = detail_image(run, oid)
        caption = (
            "Full-resolution crop"
            if original
            else "96×96 crop (the original image is not available)"
        )
        st.image(img, caption=caption)
    except FileNotFoundError as exc:
        st.warning(str(exc))

    st.write(
        {
            "main class": FEATURES.get(row["morphology"], row["morphology"]),
            "confidence": round(float(row["score"]), 3),
            "coordinates (x, y)": (round(float(row["x"]), 1), round(float(row["y"]), 1)),
            "ellipticity": round(float(row["ellipticity"]), 3),
            "C / A / S": (
                round(float(row["C"]), 2),
                round(float(row["A"]), 2),
                round(float(row["S"]), 2),
            ),
            "color": (
                "red"
                if float(row["color_index"]) > COLOR_THRESHOLD
                else "blue"
                if float(row["color_index"]) < -COLOR_THRESHOLD
                else "white"
            ),
        }
    )

    st.caption(
        "Zoobot estimates vote fractions. Dependent answers are shown as joint "
        "probabilities; they are not certainties and are not validated for Roman."
    )
    with st.expander("All Zoobot features"):
        st.dataframe(pd.DataFrame([
            {"feature": title, "joint probability": float(row[key])}
            for key, title in FEATURES.items() if key in row and pd.notna(row[key])
        ]), hide_index=True)

    raw_neighbors = row.get("neighbors")
    raw_distances = row.get("neighbor_dist")
    neighbors = list(raw_neighbors) if hasattr(raw_neighbors, "__len__") else []
    distances = list(raw_distances) if hasattr(raw_distances, "__len__") else []
    if neighbors:
        st.write(
            "Nearest neighbors: "
            + ", ".join(
                f"{int(oid)} ({float(distances[i]):.3f})"
                if i < len(distances)
                else f"{int(oid)}"
                for i, oid in enumerate(neighbors[:3])
            )
        )

    flags = []
    if int(row["flags"]) & 1:
        flags.append("edge")
    if int(row["flags"]) & 2:
        flags.append("saturated")
    if int(row["flags"]) & 4:
        flags.append("overlap")
    st.write("Flags: " + (", ".join(flags) if flags else "none"))
    if st.button("Find similar", key=f"similar_{oid}"):
        st.session_state["similar_request"] = int(oid)
        st.rerun()
    st.caption("Review labels are saved to runs/…/labels.csv.")
    columns = st.columns(len(LABEL_CHOICES))
    for column, (label, text) in zip(columns, LABEL_CHOICES):
        if column.button(text, key=f"label_{label}_{oid}"):
            written = save_label(run, row, label)
            st.success(f'Label "{text}" saved to {written.name}.')


def _run_root() -> Path | None:
    requested = st.session_state.get("run_root")
    if requested:
        return Path(requested)
    names = discover_runs(RUNS_DIR)
    if not names:
        st.error("No processed images. Open an image with the launcher.")
        return None
    default_run = os.environ.get("RAREZAS_RUN_ID")
    index = names.index(default_run) if default_run in names else 0
    name = st.sidebar.selectbox("Run", names, index=index, key="run")
    return RUNS_DIR / name


def main() -> None:
    st.set_page_config(page_title="Roman Explorer", layout="wide")
    st.title("Roman image explorer")

    root = _run_root()
    if root is None:
        return
    run = load_run(root)
    cfg = load_config()
    vocab = load_vocab()
    cfg["image"] = (yaml.safe_load(Path(run.config).read_text()) or {}).get("image", {})

    try:
        objects = load_objects(run)
        embeddings = load_embeddings(run, objects) if run.embeddings.exists() else None
    except (SchemaError, OSError, ValueError) as exc:
        st.error(str(exc))
        return

    similar_request = st.session_state.pop("similar_request", None)
    direct_filter = st.session_state.pop("direct_filter", None)
    if similar_request is not None or direct_filter is not None:
        filt = direct_filter or {
            "similar_to": int(similar_request),
            "limit": 20,
            "max_distance": 0.6,
        }
        try:
            _direct_search(filt, root, objects, embeddings, cfg)
        except FilterError as exc:
            st.session_state["search_error"] = str(exc)
            st.session_state["search_run"] = str(root.resolve())

    with st.sidebar.expander("Filters", expanded=True):
        feature = st.selectbox(
            "Zoobot feature", [None, *[key for key in FEATURES if key in objects]],
            format_func=lambda value: FEATURES[value] if value else "Any",
            key="filter_feature",
        )
        feature_min = st.slider(
            "Minimum joint probability", 0.0, 1.0, 0.0, 0.05,
            disabled=feature is None,
        )
        forma_label = st.selectbox(
            "Shape",
            ["Any", *FORMA_CHOICES],
            key="filter_forma",
            help="Image measurements, not morphological classes.",
        )
        manual: dict = {}
        if feature:
            manual["feature"] = feature
            manual["feature_min"] = feature_min
        if forma_label != "Any":
            manual["forma"] = FORMA_CHOICES[forma_label]
        try:
            filtered = execute(
                parse_filter({"order_by": "score", **manual}, vocab),
                objects,
                embeddings,
                cfg,
            )
        except FilterError as exc:
            st.error(str(exc))
            filtered = objects
        st.caption(f"{len(filtered)} objects match the filters")

    with st.sidebar.expander("Search options"):
        preferred_provider = cfg["llm"].get("provider", "openai_compat")
        provider_index = PROVIDERS.index(preferred_provider) if preferred_provider in PROVIDERS else 0
        provider_name = st.selectbox(
            "Provider", PROVIDERS, index=provider_index, key="provider"
        )
        models = _models(provider_name, _model_signature(cfg))
        preferred_model = cfg["llm"]["model"]
        if not models:
            st.warning(
                f'The provider "{provider_name}" is not responding; use a concrete '
                "model only if you know it is available."
            )
            models = [preferred_model]
        elif preferred_model not in models:
            models.insert(0, preferred_model)
        current = st.session_state.get("model")
        if current and current not in models:
            models = [current] + models
        model = st.selectbox(
            "Model", models, index=models.index(preferred_model),
            key="model", accept_new_options=True,
        )

    image_container = st.container()

    with st.form("search_form"):
        query = st.text_input(
            "Search objects", placeholder="For example: elongated objects",
            key="query",
        )
        submitted = st.form_submit_button("Search")
    st.caption(
        "Search by Zoobot feature, shape measurements, color, position or similarity. "
        "Classifications are estimates, not certainties."
    )

    default_rows = filtered
    if submitted:
        st.session_state.pop("search_result", None)
        st.session_state.pop("search_error", None)
        st.session_state["search_run"] = str(root.resolve())
        st.session_state["results_page"] = 1
        if query.strip():
            try:
                with st.spinner("Interpreting the search..."):
                    provider = make_provider(cfg, provider_name, model)
                    result = answer(
                        query, provider, objects, embeddings, vocab, cfg,
                        Path(cfg["paths"]["results"]),
                    )
                    st.session_state["search_result"] = result
                    if result.clarify is None:
                        history = st.session_state.setdefault("query_history", [])
                        history.append({"query": query.strip(), "filt": dict(result.filt)})
                        del history[:-10]
            except (ProviderError, QueryError) as exc:
                st.session_state["search_error"] = str(exc)

    result = st.session_state.get("search_result")
    error = st.session_state.get("search_error")
    same_run = st.session_state.get("search_run") == str(root.resolve())
    if same_run and error:
        st.error(error)
        rows = objects.iloc[0:0]
    elif same_run and result is not None:
        rows = result.rows
        if manual and result.clarify is None:
            try:
                rows = _execute_with_sidebar(result.filt, manual, objects, embeddings, cfg, vocab)
            except FilterError as exc:
                st.error(str(exc))
                rows = objects.iloc[0:0]
        if (result.filt.get("order_by", "score") == "score"
                and "similar_to" not in result.filt
                and "feature" not in result.filt and "feature" not in manual):
            rows = _presentation_order(rows)
        if result.clarify:
            st.info(result.clarify)
        else:
            interpretation = result.interpreted
            source = getattr(result, "source", "llm")
            note = {"reglas": " · rules", "manual": " · manual filter"}.get(source, "")
            st.markdown(f"Interpreted as: {interpretation}{note}")
            with st.expander("View applied filters"):
                st.json(result.filt)
            _filter_editor(run, result, objects, embeddings, cfg, vocab)
    else:
        rows = default_rows
        if result is not None and not same_run:
            st.info("The previous search belongs to another image. Press Search to apply it here.")

    st.download_button(
        "Download results (CSV)",
        data=rows.to_csv(index=False).encode("utf-8"),
        file_name=f"{root.name}-objects.csv",
        mime="text/csv",
    )

    pages = max(1, (len(rows) + 19) // 20)
    if "results_page" not in st.session_state or st.session_state["results_page"] > pages:
        st.session_state["results_page"] = 1
    with st.sidebar:
        page = st.number_input(
            "Page", min_value=1, max_value=pages, value=None, step=1,
            key="results_page",
        )
        history = st.session_state.get("query_history", [])
        if history:
            with st.expander("Recent searches"):
                for index, item in enumerate(reversed(history[-8:])):
                    text = item["query"]
                    label = text if len(text) <= 32 else text[:31] + "…"
                    if st.button(label, key=f"history_{index}"):
                        st.session_state["direct_filter"] = dict(item["filt"])
                        st.rerun()
    visible_rows = rows.iloc[(page - 1) * 20:page * 20]
    with image_container:
        original = st.checkbox(
            "Zoom at original resolution (may use more memory)",
            key="original_resolution",
        )
        try:
            _show_zoomable(annotated_preview(run, visible_rows, original=original))
            st.caption(
                ("Original resolution. " if original else "Reduced view. ")
                + "Zoom with the mouse wheel and drag to pan. "
                "Cutouts are shown in the sidebar."
            )
        except OSError as exc:
            st.error(str(exc))
    if rows.empty and not (same_run and (error or (result and result.clarify))):
        st.info("No objects match. Try another search.")

    with st.sidebar:
        st.subheader(f"Objects shown: {len(visible_rows)} of {len(rows)}")
        for _, row in visible_rows.iterrows():
            oid = int(row["oid"])
            cutout = run.cutouts / f"{oid}.png"
            if cutout.exists():
                st.image(str(cutout), width=160)
            else:
                st.warning(f"Missing cutout for object {oid}.")
            st.caption(f"Object {oid} · {describe_characteristics(row, vocab)}")
            if st.button(f"View object {oid}", key=f"object_{oid}"):
                st.session_state["selected_oid"] = oid
        selected = st.session_state.get("selected_oid")
        if selected in set(visible_rows["oid"].astype(int)):
            _show_detail(run, objects, int(selected))


if __name__ == "__main__":
    main()
