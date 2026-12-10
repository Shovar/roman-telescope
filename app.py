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
from rarezas.llm.query import answer
from rarezas.llm.registry import make_provider
from rarezas.llm.schema import parse_filter
from rarezas.tables import SchemaError, read_objects

REPO = Path(__file__).resolve().parent
RUNS_DIR = REPO / "runs"
PROVIDERS = ("openai_compat", "opencode")
FALLBACK_MODELS = ("llama3.2:3b", "github-copilot/claude-sonnet-5")
COLOR_THRESHOLD = 0.05
TIPO_CHOICES = {"Galaxia": "galaxia", "Estrella": "estrella"}
FORMA_CHOICES = {
    "Redonda": "redonda",
    "Alargada": "alargada",
    "Muy alargada": "muy_alargada",
    "Asimétrica": "asimetrica",
    "Compacta": "compacta",
    "Difusa": "difusa",
    "Suave": "suave",
}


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


def load_objects(run) -> pd.DataFrame:
    """Object table; a stale schema raises the pipeline hint."""
    return read_objects(run)


def _image_meta(run) -> tuple[int, int, str | None]:
    saved = yaml.safe_load(Path(run.config).read_text()) or {}
    image = saved.get("image", {})
    width = int(image.get("width") or 0)
    height = int(image.get("height") or 0)
    return width, height, image.get("path")


def detail_image(run, oid: int) -> tuple[Image.Image, bool]:
    """Full-resolution crop, or the saved 96x96 cutout as a fallback."""
    objects = load_objects(run)
    selected = objects[objects["oid"] == int(oid)]
    if selected.empty:
        raise KeyError(f"no existe el objeto {oid}")
    row = selected.iloc[0]
    _, _, path = _image_meta(run)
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
    raise FileNotFoundError(f"no hay imagen para el objeto {oid}")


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


def annotated_preview(
    run, rows: pd.DataFrame, *, original: bool = False
) -> Image.Image:
    width, height, path = _image_meta(run)
    saved = yaml.safe_load(Path(run.config).read_text()) or {}
    if original:
        if not path or not Path(path).exists():
            raise FileNotFoundError("La imagen original ya no está disponible.")
        crop = saved.get("image", {}).get("crop")
        image = load_rgb(Path(path), tuple(crop) if crop else None)
    else:
        with Image.open(run.preview) as preview:
            image = preview.convert("RGB")
    sx = image.width / width if width else 1.0
    sy = image.height / height if height else 1.0
    draw = ImageDraw.Draw(image)
    for row in rows.itertuples():
        x0, y0, x1, y1 = object_bounds(row, saved)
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


def describe_characteristics(row: pd.Series, vocab: dict) -> str:
    parts = []
    for field, label, suffix in (
        ("ellipticity", "Elipticidad", ""),
        ("A", "asimetría", ""),
        ("color_index", "índice de color", ""),
        ("area", "área detectada", " píxeles"),
    ):
        value = row.get(field)
        if value is not None and pd.notna(value) and math.isfinite(float(value)):
            text = f"{label}: {float(value):.2f}{suffix}"
            if field == "ellipticity" and value >= vocab["alargada"]["ellipticity_min"]:
                text += " (alargada)"
            elif field == "A" and value >= vocab["asimetrica"]["A_min"]:
                text += " (asimétrica)"
            parts.append(text)
    return "; ".join(parts) if parts else "Medidas no disponibles"


@st.cache_data(ttl=300)
def _models(provider_name: str) -> list[str]:
    return list_models(provider_name, load_config())


def _show_zoomable(image: Image.Image) -> None:
    buffer = io.BytesIO()
    image.save(buffer, format="JPEG", quality=95)
    encoded = base64.b64encode(buffer.getvalue()).decode("ascii")
    st.iframe(
        f"""
        <div style="font:14px sans-serif">
          <label for="zoom">Ampliación</label>
          <input id="zoom" type="range" min="100" max="800" value="100" step="25">
          <output id="value" for="zoom">100%</output>
          <div style="height:600px;overflow:auto;background:#111">
            <img id="image" alt="Imagen astronómica con recuadros de los objetos mostrados"
              src="data:image/jpeg;base64,{encoded}" style="display:block;width:100%;max-width:none">
          </div>
        </div>
        <script>
          const slider = document.getElementById('zoom');
          slider.addEventListener('input', () => {{
            document.getElementById('image').style.width = slider.value + '%';
            document.getElementById('value').textContent = slider.value + '%';
          }});
        </script>
        """,
        height=650,
        alt="Vista ampliable de la imagen con los objetos detectados",
    )


def _show_detail(run, objects: pd.DataFrame, oid: int) -> None:
    selected = objects[objects["oid"] == int(oid)]
    if selected.empty:
        return
    row = selected.iloc[0]
    st.subheader(f"Objeto {oid}")
    try:
        img, original = detail_image(run, oid)
        caption = (
            "Recorte a resolución completa"
            if original
            else "Recorte 96×96 (la imagen original no está disponible)"
        )
        st.image(img, caption=caption)
    except FileNotFoundError as exc:
        st.warning(str(exc))

    st.write(
        {
            "score": round(float(row["score"]), 3),
            "elipticidad": round(float(row["ellipticity"]), 3),
            "C / A / S": (
                round(float(row["C"]), 2),
                round(float(row["A"]), 2),
                round(float(row["S"]), 2),
            ),
            "color": (
                "rojo"
                if float(row["color_index"]) > COLOR_THRESHOLD
                else "azul"
                if float(row["color_index"]) < -COLOR_THRESHOLD
                else "blanco"
            ),
        }
    )

    raw_neighbors = row.get("neighbors")
    raw_distances = row.get("neighbor_dist")
    neighbors = list(raw_neighbors) if hasattr(raw_neighbors, "__len__") else []
    distances = list(raw_distances) if hasattr(raw_distances, "__len__") else []
    if neighbors:
        st.write(
            "Vecinos más cercanos: "
            + ", ".join(
                f"{int(oid)} ({float(distances[i]):.3f})"
                if i < len(distances)
                else f"{int(oid)}"
                for i, oid in enumerate(neighbors[:3])
            )
        )

    flags = []
    if int(row["flags"]) & 1:
        flags.append("borde")
    if int(row["flags"]) & 2:
        flags.append("saturado")
    if int(row["flags"]) & 4:
        flags.append("solape")
    st.write("Flags: " + (", ".join(flags) if flags else "ninguno"))

def _run_root() -> Path | None:
    requested = st.session_state.get("run_root")
    if requested:
        return Path(requested)
    names = discover_runs(RUNS_DIR)
    if not names:
        st.error("No hay imágenes procesadas. Abre una imagen con el lanzador.")
        return None
    default_run = os.environ.get("RAREZAS_RUN_ID")
    index = names.index(default_run) if default_run in names else 0
    name = st.sidebar.selectbox("Ejecución", names, index=index, key="run")
    return RUNS_DIR / name


def main() -> None:
    st.set_page_config(page_title="Explorador Roman", layout="wide")
    st.title("Explorador de imágenes Roman")

    root = _run_root()
    if root is None:
        return
    run = load_run(root)
    cfg = load_config()
    vocab = load_vocab()
    cfg["image"] = (yaml.safe_load(Path(run.config).read_text()) or {}).get("image", {})

    try:
        objects = load_objects(run)
        embeddings = np.load(run.embeddings) if run.embeddings.exists() else None
    except (SchemaError, OSError, ValueError) as exc:
        st.error(str(exc))
        return

    has_p_star = "p_star" in objects.columns and bool(objects["p_star"].notna().any())
    if not has_p_star and st.session_state.get("filter_tipo") not in (None, "Cualquiera"):
        st.session_state["filter_tipo"] = "Cualquiera"
    with st.sidebar.expander("Filtros", expanded=True):
        tipo_label = st.selectbox(
            "Tipo",
            ["Cualquiera", *TIPO_CHOICES] if has_p_star else ["Cualquiera"],
            key="filter_tipo",
            help="Estrella usa p_star; galaxia es el resto de objetos.",
        )
        if not has_p_star:
            st.caption("Esta ejecución no tiene p_star: el tipo no se puede filtrar.")
        forma_label = st.selectbox(
            "Forma",
            ["Cualquiera", *FORMA_CHOICES],
            key="filter_forma",
            help="Medidas de la imagen, no clases morfológicas.",
        )
        manual: dict = {}
        if tipo_label != "Cualquiera":
            manual["tipo"] = TIPO_CHOICES[tipo_label]
        if forma_label != "Cualquiera":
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
        st.caption(f"{len(filtered)} objetos cumplen los filtros")

    with st.sidebar.expander("Opciones de búsqueda"):
        preferred_provider = cfg["llm"].get("provider", "openai_compat")
        provider_index = PROVIDERS.index(preferred_provider) if preferred_provider in PROVIDERS else 0
        provider_name = st.selectbox(
            "Proveedor", PROVIDERS, index=provider_index, key="provider"
        )
        models = _models(provider_name) or list(FALLBACK_MODELS)
        preferred_model = cfg["llm"]["model"]
        if preferred_model not in models:
            models.insert(0, preferred_model)
        current = st.session_state.get("model")
        if current and current not in models:
            models = [current] + models
        model = st.selectbox(
            "Modelo", models, index=models.index(preferred_model),
            key="model", accept_new_options=True,
        )

    image_container = st.container()

    with st.form("search_form"):
        query = st.text_input(
            "Buscar objetos", placeholder="Por ejemplo: objetos alargados",
            key="query",
        )
        submitted = st.form_submit_button("Buscar")
    st.caption(
        "Busca por forma, tipo, color, posición o similitud con otro objeto. "
        "El tipo (galaxia/estrella) usa la probabilidad p_star de la ejecución; "
        "la forma usa las medidas de la imagen, no un clasificador morfológico."
    )

    default_rows = filtered
    if submitted:
        st.session_state.pop("search_result", None)
        st.session_state.pop("search_error", None)
        st.session_state["search_run"] = str(root.resolve())
        st.session_state["results_page"] = 1
        if query.strip():
            try:
                with st.spinner("Interpretando la búsqueda..."):
                    provider = make_provider(cfg, provider_name, model)
                    result = answer(
                        query, provider, objects, embeddings, vocab, cfg,
                        Path(cfg["paths"]["results"]),
                    )
                    st.session_state["search_result"] = result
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
        if manual:
            rows = rows[rows["oid"].isin(set(filtered["oid"]))]
        if result.clarify:
            st.info(result.clarify)
        else:
            interpretation = result.interpreted.replace(
                "más raras", "con mayor puntuación de anomalía"
            )
            st.markdown(f"Interpretado como: {interpretation}")
            with st.expander("Ver filtros aplicados"):
                st.json(result.filt)
    else:
        rows = default_rows
        if result is not None and not same_run:
            st.info("La búsqueda anterior pertenece a otra imagen. Pulsa Buscar para aplicarla aquí.")

    pages = max(1, (len(rows) + 19) // 20)
    if "results_page" not in st.session_state or st.session_state["results_page"] > pages:
        st.session_state["results_page"] = 1
    with st.sidebar:
        page = st.number_input(
            "Página", min_value=1, max_value=pages, value=None, step=1,
            key="results_page",
        )
    visible_rows = rows.iloc[(page - 1) * 20:page * 20]
    with image_container:
        original = st.checkbox(
            "Zoom con resolución original (puede consumir más memoria)",
            key="original_resolution",
        )
        try:
            _show_zoomable(annotated_preview(run, visible_rows, original=original))
            st.caption(
                ("Resolución original. " if original else "Vista reducida. ")
                + "Amplía con el control y desplázate por la imagen. "
                "Los recortes se muestran en la barra lateral."
            )
        except OSError as exc:
            st.error(str(exc))
    if rows.empty and not (same_run and (error or (result and result.clarify))):
        st.info("No hay objetos que coincidan. Prueba otra búsqueda.")

    with st.sidebar:
        st.subheader(f"Objetos mostrados: {len(visible_rows)} de {len(rows)}")
        for _, row in visible_rows.iterrows():
            oid = int(row["oid"])
            cutout = run.cutouts / f"{oid}.png"
            if cutout.exists():
                st.image(str(cutout), width=160)
            else:
                st.warning(f"Falta el recorte del objeto {oid}.")
            st.caption(f"Objeto {oid} · {describe_characteristics(row, vocab)}")
            if st.button(f"Ver objeto {oid}", key=f"object_{oid}"):
                st.session_state["selected_oid"] = oid
        selected = st.session_state.get("selected_oid")
        if selected in set(visible_rows["oid"].astype(int)):
            _show_detail(run, objects, int(selected))


if __name__ == "__main__":
    main()
