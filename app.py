"""Streamlit app: ranking, object detail, gallery and NL search."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
import streamlit as st
import yaml
from PIL import Image, ImageDraw

from rarezas.config import load_config, load_run, load_vocab
from rarezas.llm.base import ProviderError, QueryError
from rarezas.llm.catalog import list_models
from rarezas.llm.query import answer
from rarezas.llm.registry import make_provider
from rarezas.tables import SchemaError, read_objects

REPO = Path(__file__).resolve().parent
RUNS_DIR = REPO / "runs"
PROVIDERS = ("openai_compat", "opencode")
FALLBACK_MODELS = ("llama3.2:3b", "github-copilot/claude-sonnet-5")
COLOR_THRESHOLD = 0.05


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
    width, height, path = _image_meta(run)
    side = max(int(row.get("size", 0) or 0), 64)
    x, y = float(row["x"]), float(row["y"])
    if path and Path(path).exists():
        try:
            with Image.open(path) as original:
                img = original.convert("RGB")
                image_width, image_height = img.size
                left = int(max(0, min(image_width - side, x - side / 2)))
                top = int(max(0, min(image_height - side, y - side / 2)))
                box = (left, top, left + side, top + side)
                return img.crop(box), True
        except OSError:
            pass
    cutout = Path(run.cutouts) / f"{int(oid)}.png"
    if cutout.exists():
        with Image.open(cutout) as img:
            return img.convert("RGB"), False
    raise FileNotFoundError(f"no hay imagen para el objeto {oid}")


@st.cache_data(ttl=300)
def _models(provider_name: str) -> list[str]:
    return list_models(provider_name, load_config())


def _show_preview(run, objects: pd.DataFrame, rows: pd.DataFrame) -> None:
    preview = Path(run.preview)
    if not preview.exists():
        return
    width, _, _ = _image_meta(run)
    img = Image.open(preview).convert("RGB")
    scale = img.width / width if width else 1.0
    draw = ImageDraw.Draw(img)
    area_max = float(objects["area"].max()) if len(objects) else 1.0
    marked = set(rows["oid"].head(500))
    for row in objects.itertuples():
        if row.oid not in marked:
            continue
        radius = marker_radius(row.area, area_max)
        x, y = float(row.x) * scale, float(row.y) * scale
        draw.ellipse(
            [x - radius, y - radius, x + radius, y + radius],
            outline=marker_color(row.score),
            width=2,
        )
    st.image(img, caption="Vista general con los objetos filtrados")


def _show_gallery(run, rows: pd.DataFrame, gallery_n: int) -> None:
    st.subheader("Galería")
    columns = st.columns(5)
    for index, (_, row) in enumerate(rows.head(gallery_n).iterrows()):
        oid = int(row["oid"])
        with columns[index % 5]:
            cutout = Path(run.cutouts) / f"{oid}.png"
            if cutout.exists():
                st.image(str(cutout))
            if st.button(f"#{oid}", key=f"oid_{oid}"):
                st.session_state["selected_oid"] = oid
                st.rerun()


def _cached_explanation(run, oid: int) -> str | None:
    path = Path(run.explanations)
    if not path.exists():
        return None
    table = pd.read_parquet(path)
    match = table[table["oid"] == int(oid)]
    if match.empty:
        return None
    return str(match.iloc[-1]["text"])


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
                else "neutro"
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

    text = _cached_explanation(run, oid)
    if text:
        st.markdown(text)
        st.caption("Generada automáticamente a partir de la ficha.")


def _run_root() -> Path | None:
    requested = st.session_state.get("run_root")
    if requested:
        return Path(requested)
    names = discover_runs(RUNS_DIR)
    if not names:
        st.error("no hay ejecuciones en runs/; ejecuta antes rarezas run")
        return None
    name = st.sidebar.selectbox("Ejecución", names, key="run")
    return RUNS_DIR / name


def main() -> None:
    st.set_page_config(page_title="Rarezas Roman", layout="wide")
    st.title("Buscador de rarezas — Roman")

    root = _run_root()
    if root is None:
        return
    run = load_run(root)
    cfg = load_config()

    with st.sidebar:
        provider_name = st.selectbox("Proveedor", PROVIDERS, key="provider")
        models = _models(provider_name) or list(FALLBACK_MODELS)
        current = st.session_state.get("model")
        if current and current not in models:
            models = [current] + models
        model = st.selectbox(
            "Modelo", models, key="model", accept_new_options=True
        )
        threshold = st.slider(
            "Umbral de rareza", 0.0, 1.0, 0.0, 0.01, key="threshold"
        )
        gallery_n = st.slider(
            "Objetos en la galería", 5, 50, 20, 1, key="gallery_n"
        )

    try:
        objects = load_objects(run)
    except SchemaError as exc:
        st.error(str(exc))
        return
    embeddings = (
        np.load(run.embeddings) if Path(run.embeddings).exists() else None
    )

    query = st.text_input("Busca en lenguaje natural", key="query")
    rows = objects.sort_values(
        ["score", "oid"], ascending=[False, True], kind="mergesort"
    )
    rows = rows[rows["score"] >= threshold]

    if query.strip():
        try:
            provider = make_provider(cfg, provider_name, model)
            result = answer(
                query,
                provider,
                objects,
                embeddings,
                load_vocab(),
                cfg,
                Path(cfg["paths"]["results"]),
            )
        except (ProviderError, QueryError) as exc:
            st.error(str(exc))
        else:
            if result.clarify:
                st.info(result.clarify)
            else:
                st.markdown(f"Interpretado como: {result.interpreted}")
                with st.expander("Filtro JSON"):
                    st.json(result.filt)
                rows = result.rows

    if not rows.empty:
        _show_preview(run, objects, rows)
        _show_gallery(run, rows, gallery_n)
        selected = st.session_state.get("selected_oid")
        if selected is None:
            selected = int(rows.iloc[0]["oid"])
        _show_detail(run, objects, int(selected))


if __name__ == "__main__":
    main()
