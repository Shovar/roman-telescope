# Buscador de rarezas en imágenes de Roman — Plan de implementación

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Un pipeline local que detecte objetos en una imagen pública de Roman, los puntúe por rareza con explicabilidad, y una app Streamlit que traduzca consultas en español a filtros validados y redacte explicaciones sin inventar.

**Architecture:** Siete pasos de procesado (`ingest`, `detect`, `filtering`, `cutout`, `embed`, `morph`, `score`) que leen y escriben Parquet/`.npy` en `runs/<run_id>/`, más una CLI (`rarezas run | eval | report`) y una app Streamlit que consume los mismos artefactos. El LLM nunca toca la puntuación: solo produce filtros JSON que se validan contra un esquema y explicaciones construidas desde la ficha.

**Tech Stack:** Python 3.11 con `uv`, `numpy`, `scipy`, `sep`, `scikit-learn`, `torch` (MPS), `transformers` (DINOv2-small), `pyarrow`, `pillow`, `streamlit`, `httpx`, `pyyaml`, `pytest`.

**Spec:** `docs/superpowers/specs/2026-12-08-buscador-rarezas-roman-design.md` (diseño de referencia) y `Spec buscador de rarezas en imágenes de Roman.md` (spec original). El plan argumenta desde el diseño: el ejecutor lee los dos.

## Global Constraints

- Python `>=3.11`; todo se ejecuta con `uv run` desde la raíz del repo. El Python del sistema (3.9) no se toca.
- Proyecto local y desechable: sin API web, sin base de datos, sin CI, sin publicación.
- Fuera de alcance: FITS, ASDF, WCS como coordenadas, catálogos, multiépoca, `anthropic_api`, `copilot_cli`.
- La imagen original **nunca se modifica**; todo lo derivado va a `runs/<run_id>/`.
- Tiles de `512` px con `64` px de solape; detección a `1.5σ` con `minarea=5`; dedupe a `< 3` px; borde a `8` px; saturación a `> 5 %`.
- Recorte de lado `max(64, 3 × kron_radius)`, reescalado a `96×96`, normalización `asinh(a=0.1)`.
- Embedding: `facebook/dinov2-small`, 384 dims, L2-normalizado, lotes de 128, entrada 224×224.
- Rareza: LOF `k=20` peso `0.4`, IsolationForest sobre PCA `32` peso `0.4`, morfología MAD peso `0.2`; 8 vecinos.
- LLM a temperatura `0`, un solo reintento ante fallo de validación, filtros siempre validados contra el esquema y construidos con lista blanca.
- Explicación: máximo `80` palabras en español, tres partes, sin clasificar, sin números que no estén en la ficha; si falla tras reintento **no se muestra**.
- Semilla `42` en `config/default.yaml`; `oid` estable; artefactos reproducibles.
- Textos de UI, prompts y mensajes de error en español; identificadores y docstrings en inglés.
- Claves de API solo por variable de entorno; `config.yaml` guarda el **nombre** de la variable.
- Cada paso lee y escribe en disco: `rarezas run --steps detect,filtering` debe funcionar sin repetir `ingest`.

## Review Focus

Cinco entradas que el spec no nombra y que romperían el prototipo en manos reales. Cada una tiene su test en la tarea que posee el código.

1. **Poblaciones degeneradas** (menos de 21 objetos, o `MAD = 0` en una columna morfológica): el score debe seguir produciendo un orden válido, sin divisiones por cero ni `k` mayor que `n`.
2. **Imagen en modo no RGB** (paleta, escala de grises, LA, CMYK, 16 bits): `ingest` la normaliza a RGB sin reventar y sin cambiar el original.
3. **Original ausente al abrir una ficha**: la app cae al recorte 96×96 guardado y lo avisa, en vez de lanzar `FileNotFoundError`.
4. **LLM caído o modelo inexistente** (Ollama apagado, modelo mal escrito, `opencode` con exit code ≠ 0): mensaje claro en español, sin traceback, y la app sigue navegable.
5. **Artefactos de una ejecución antigua** (a `objects.parquet` le falta una columna que el código ya espera): mensaje legible indicando que hay que reejecutar, no un `KeyError`.

---

## Hito 1 — Esqueleto, CLI y sintética

### Task 1: Proyecto, entorno y configuración

**Files:**
- Create: `pyproject.toml`, `.gitignore`, `src/rarezas/__init__.py`, `src/rarezas/config.py`, `src/rarezas/tables.py`
- Create: `config/default.yaml`, `config/vocab.yaml`
- Test: `tests/test_config.py`

**Interfaces:**
- Consumes: nada.
- Produces:
  - `class ConfigError(Exception)`
  - `def load_config(path: Path | None = None) -> dict` — YAML + defaults, resuelve `paths.*` contra `Path.cwd()`.
  - `@dataclass(frozen=True) class RunPaths` con `root, config, tiles, objects, embeddings, cutouts, preview, explanations, log, results: Path`.
  - `def new_run(image: Path, cfg: dict, run_id: str | None = None, runs_dir: Path | None = None) -> RunPaths` — crea el directorio, escribe `config.yaml` con `run_id`, `created_at`, sha256 de la imagen, versiones y seed.
  - `def load_run(root: Path) -> RunPaths`
  - `class SchemaError(Exception)` en `tables.py` — artefacto con columnas que el código ya no reconoce.

- [ ] **Step 1: Inicializar repo y entorno**

```bash
git init && git add -A && git commit -m "chore: spec and design"
uv init --python 3.11 --no-workspace
uv add numpy scipy sep scikit-learn torch transformers pyarrow pillow streamlit httpx pyyaml
uv add --dev pytest
```

`pyproject.toml` añade `[project.scripts] rarezas = "rarezas.cli:main"`, `[tool.pytest.ini_options] testpaths = ["tests"]` y `markers = ["slow: integración y coste"]`.

```bash
printf 'data/\nruns/\ncache/\nresults/\n.venv/\ntests/fixtures/generated/\n__pycache__/\n' > .gitignore
```

- [ ] **Step 2: Escribir el test que falla**

```python
# tests/test_config.py
def test_defaults_and_override(tmp_path):
    cfg = load_config()
    assert cfg["tile"]["size"] == 512 and cfg["seed"] == 42
    assert abs(sum(cfg["score"]["weights"].values()) - 1.0) < 1e-9
    override = tmp_path / "c.yaml"; override.write_text("score:\n  lof_k: 5\n")
    assert load_config(override)["score"]["lof_k"] == 5

def test_unknown_key_is_error(tmp_path):
    bad = tmp_path / "c.yaml"; bad.write_text("tile:\n  tamano: 512\n")
    with pytest.raises(ConfigError):
        load_config(bad)

def test_new_run_writes_config_and_dirs(tmp_path):
    image = tmp_path / "img.png"
    Image.new("RGB", (32, 32), (5, 5, 5)).save(image)
    run = new_run(image, load_config(), run_id="r1", runs_dir=tmp_path / "runs")
    assert run.objects.parent.name == "r1" and run.cutouts.is_dir()
    saved = yaml.safe_load(run.config.read_text())
    assert saved["seed"] == 42 and len(saved["image"]["sha256"]) == 64
```

- [ ] **Step 3: Verificar que falla**

Run: `uv run pytest tests/test_config.py -v` → FAIL `ModuleNotFoundError: rarezas.config`.

- [ ] **Step 4: Implementar**

`load_config` fusiona recursivamente defaults ← fichero del usuario y **valida el conjunto de claves** contra `DEFAULT_CONFIG` (una clave desconocida es error, no se ignora en silencio). `new_run` genera `run_id = f"{utcnow:%Y%m%d-%H%M%S}-{image.stem}"` cuando no se le pasa. `config/default.yaml` lleva exactamente las claves y valores de §6.5 del diseño. `config/vocab.yaml`, el contenido de §6.5.

`tables.py` define ahora solo `write_parquet(df, path)` / `read_parquet(path)` con dtypes explícitos; el esquema de objetos llega en Task 8.

- [ ] **Step 5: Pasar y commitear**

Run: `uv run pytest tests/test_config.py -v` → PASS.

```bash
git add -A && git commit -m "feat: project scaffold, config loader and run layout"
```

### Task 2: Imagen sintética determinista

**Files:**
- Create: `tests/fixtures/make_synthetic.py`, `tests/conftest.py`
- Test: `tests/test_synthetic.py`

**Interfaces:**
- Produces:
  - `@dataclass class InjectedObject: kind: str; x: float; y: float; radius: float; contrast: float; color: str`
  - `@dataclass class SyntheticScene: image: Image.Image; objects: list[InjectedObject]; width: int; height: int`
  - `def make_scene(seed: int = 42, width: int = 3000, height: int = 3000) -> SyntheticScene`
  - `def save_scene(scene: SyntheticScene, out_dir: Path) -> tuple[Path, Path]` → `synthetic.png` + `synthetic.json`
  - Fixtures de sesión: `synthetic_image` (Path al PNG) y `synthetic_scene`. La fixture `synthetic_run` (pipeline completo ya ejecutado en un `tmp` de sesión) se añade en Task 13, cuando existe el pipeline.

- [ ] **Step 1: Escribir el test que falla**

```python
def test_deterministic_and_chromatic():
    a, b = make_scene(seed=42), make_scene(seed=42)
    assert np.array_equal(np.asarray(a.image), np.asarray(b.image))
    assert a.objects == b.objects
    assert a.image.mode == "RGB" and a.image.size == (3000, 3000)
    assert {o.kind for o in a.objects} >= {"ring", "merger", "arc", "tail"}
    assert len(a.objects) == 8
    assert {o.color for o in a.objects} == {"rojo", "azul"}

def test_injected_objects_are_marginal_and_cross_tiles():
    scene = make_scene(seed=42)
    assert all(3.5 <= o.contrast <= 8.5 for o in scene.objects)
    assert any(o.x % 512 < 40 or (o.x + o.radius) % 512 < 40 for o in scene.objects)
    assert max(o.radius for o in scene.objects) < 60
```

- [ ] **Step 2: Verificar que falla**

Run: `uv run pytest tests/test_synthetic.py -v` → FAIL `ModuleNotFoundError`.

- [ ] **Step 3: Implementar**

Fondo: `~400` objetos con Sérsic (índice `n` ∈ [0.5, 4], `b_n` con `scipy.special.gammaincinv`), semieje efectivo `1.5–12` px, amplitud 3–40σ sobre ruido gaussiano `σ = 1.0`; una cuarta parte con brazos espirales (dos arcos logarítmicos de gaussians). Estrellas: gaussianas con FWHM `2.2–2.8` px. Inyectados: anillo (anillo gaussiano de radio `r`), par fusionándose (dos Sérsic unidos por un puente), arco (segmento de anillo), cola (gaussiana alargada curva). Cada inyectado con contraste `4–8σ`, dos colocados para cruzar `x % 512 ≈ 0`, uno con `radius < 12` pero alas exponenciales (`n = 4`) para sobrevivir al filtro de estrellas. Tinte: canal rojo o azul ×1.6 según `color`. Todo desde `np.random.default_rng(seed)`.

- [ ] **Step 4: Pasar y commitear**

Run: `uv run pytest tests/test_synthetic.py -v` → PASS.

```bash
git add -A && git commit -m "test: deterministic synthetic Roman scene with injected rarities"
```

### Task 3: `ingest` — teselado, crop y preview

**Files:**
- Create: `src/rarezas/ingest.py`, `src/rarezas/imageio.py`
- Test: `tests/test_ingest.py`

**Interfaces:**
- Consumes: `RunPaths`, `cfg`.
- Produces:
  - `@dataclass(frozen=True) class Tile: tile_id: int; x0: int; y0: int; w: int; h: int`
  - `def tile_grid(width: int, height: int, size: int, overlap: int) -> list[Tile]`
  - `def load_rgb(path: Path, crop: tuple[int,int,int,int] | None = None) -> Image.Image` — normaliza cualquier modo a RGB 8 bits.
  - `def ingest(image: Path, run: RunPaths, cfg: dict, crop: tuple[int,int,int,int] | None = None) -> list[Tile]` — escribe `tiles.parquet` y `preview.png`; guarda en `config.yaml` el tamaño final y `image.wcs` (tags TIFF 33550/33922 si existen, si no `null`; no se usa aguas abajo).
  - `def sha256_file(path: Path) -> str`

- [ ] **Step 1: Escribir el test que falla**

```python
def test_tile_grid_covers_image_without_gaps():
    tiles = tile_grid(3000, 3000, 512, 64)
    for tile in tiles:
        assert tile.w <= 512 and tile.h <= 512
    covered = np.zeros((3000, 3000), dtype=bool)
    for t in tiles:
        covered[t.y0:t.y0 + t.h, t.x0:t.x0 + t.w] = True
    assert covered.all()
    assert tiles[0].x0 == 0 and max(t.x0 + t.w for t in tiles) == 3000
    assert tiles[1].x0 == 448  # 512 - 64

@pytest.mark.parametrize("mode", ["P", "L", "LA", "CMYK", "I;16"])
def test_load_rgb_normalizes_modes(tmp_path, mode):
    src = Image.new("RGB", (64, 64), (10, 20, 30)).convert(mode)
    path = tmp_path / "img.png"; src.save(path)
    out = load_rgb(path)
    assert out.mode == "RGB" and out.size == (64, 64)

def test_ingest_writes_manifest_preview_and_leaves_original(synthetic_image, tmp_path):
    before = sha256_file(synthetic_image)
    run = new_run(synthetic_image, load_config(), run_id="ing", runs_dir=tmp_path / "runs")
    ingest(synthetic_image, run, load_config())
    assert sha256_file(synthetic_image) == before
    df = read_parquet(run.tiles); assert len(df) > 1
    assert max(Image.open(run.preview).size) <= 1600
```

- [ ] **Step 2: Verificar que falla**

Run: `uv run pytest tests/test_ingest.py -v` → FAIL.

- [ ] **Step 3: Implementar**

`tile_grid`: pasos de `size - overlap`, último tile recortado al borde. `load_rgb`: `Image.open`, `convert("RGB")`; para `I;16` escalar a 8 bits dividiendo por 257 antes de convertir; el fichero no se toca. `preview.png`: miniatura con `thumbnail((1600,1600))` sobre luminancia ecualizada al 0.5–99.5 %. `ingest` guarda el sha256 del original (ya en `config.yaml` de `new_run`) y el tamaño.

- [ ] **Step 4: Pasar y commitear**

Run: `uv run pytest tests/test_ingest.py -v` → PASS.

```bash
git add -A && git commit -m "feat: ingest with tile grid, crop and preview"
```

### Task 4: `detect` — fuentes por tile con SEP

**Files:**
- Create: `src/rarezas/detect.py`
- Test: `tests/test_detect.py`

**Interfaces:**
- Produces:
  - `def detect_tile(lum: np.ndarray, tile: Tile, cfg: dict) -> pd.DataFrame` (columnas `x, y, flux, peak, npix, a, b, theta, fwhm`, coords **del tile**)
  - `def detect_all(image: Path, tiles: list[Tile], cfg: dict) -> pd.DataFrame` (coords globales + `tile_id` + `x0, y0` de la caja)

- [ ] **Step 1: Escribir el test que falla**

```python
def test_finds_injected_stars_at_known_positions(synthetic_scene, synthetic_image):
    tiles = tile_grid(3000, 3000, 512, 64)
    dets = detect_all(synthetic_image, tiles, load_config())
    for inj in synthetic_scene.objects:
        near = dets[((dets.x - inj.x) ** 2 + (dets.y - inj.y) ** 2) < 9]
        assert len(near) >= 1, inj.kind
    assert dets.fwhm.min() > 1.0

def test_blank_tile_yields_nothing():
    noise = np.random.default_rng(0).normal(0, 1, (512, 512)).astype(np.float32)
    tile = Tile(0, 0, 0, 512, 512)
    assert len(detect_tile(noise, tile, load_config())) == 0

def test_threshold_is_1_5_sigma():
    cfg = load_config(); assert cfg["detect"]["threshold_sigma"] == 1.5
    assert cfg["detect"]["minarea"] == 5
```

- [ ] **Step 2: Verificar que falla**

Run: `uv run pytest tests/test_detect.py -v` → FAIL.

- [ ] **Step 3: Implementar**

Luminancia `0.299R + 0.587G + 0.114B` en float32. Por tile: `bkg = sep.Background(lum, bw=64, bh=64, fw=3, fh=3)`, `sub = lum - bkg`, `sep.extract(sub, thresh=1.5, err=bkg.globalrms, minarea=5)`. `fwhm = 2.3548 * sqrt(a * b)` (a,b de SEP); `flux`, `peak`, `npix` directos. Coordenadas globales `x + tile.x0`. `x0, y0` = `xmin/ymin` + offset, `size` = `max(xmax-xmin, ymax-ymin) + 1`.

- [ ] **Step 4: Pasar y commitear**

Run: `uv run pytest tests/test_detect.py -v` → PASS.

```bash
git add -A && git commit -m "feat: tiled SEP detection with FWHM estimate"
```

### Task 5: CLI y pipeline que escriben `objects.parquet` (hito 1)

**Files:**
- Create: `src/rarezas/pipeline.py`, `src/rarezas/cli.py`
- Modify: `src/rarezas/tables.py` (esquema de objetos y `write_objects`/`read_objects`)
- Test: `tests/test_cli.py`, `tests/test_tables.py`

**Interfaces:**
- Consumes: `ingest`, `detect_all`.
- Produces:
  - `def run_pipeline(image: Path, cfg: dict, run_id: str | None = None, steps: list[str] | None = None, crop: tuple[int,int,int,int] | None = None, runs_dir: Path | None = None) -> RunPaths`
  - `def main(argv: list[str] | None = None) -> int` con subcomandos `run`, `eval`, `report` (`eval`/`report` aparecen en Tasks 19 y 14). Devuelve `0` si todo fue bien.
  - `OBJECT_SCHEMA: dict[str, str]` (columna → dtype) y `def write_objects(df, run)` que rellena con NaN/lista vacía las columnas aún no calculadas.

- [ ] **Step 1: Escribir el test que falla**

```python
def test_run_writes_objects_parquet(tmp_path, synthetic_image):
    from rarezas.cli import main
    assert main(["run", "--image", str(synthetic_image), "--run-id", "h1",
                 "--runs-dir", str(tmp_path)]) == 0
    objs = read_parquet(tmp_path / "h1" / "objects.parquet")
    assert len(objs) > 100
    assert set(OBJECT_SCHEMA) <= set(objs.columns)
    assert {"x", "y", "area", "ellipticity", "flags", "oid"} <= set(objs.columns)
    assert (tmp_path / "h1" / "tiles.parquet").exists()

def test_steps_are_resumable(tmp_path, synthetic_image):
    main(["run", "--image", str(synthetic_image), "--run-id", "h1b", "--runs-dir", str(tmp_path), "--steps", "ingest"])
    assert (tmp_path / "h1b" / "tiles.parquet").exists()
    assert not (tmp_path / "h1b" / "objects.parquet").exists()
    main(["run", "--image", str(synthetic_image), "--run-id", "h1b", "--runs-dir", str(tmp_path), "--steps", "detect"])
    assert (tmp_path / "h1b" / "objects.parquet").exists()
```

- [ ] **Step 2: Verificar que falla**

Run: `uv run pytest tests/test_cli.py -v` → FAIL (no existe `rarezas.cli`).

- [ ] **Step 3: Implementar**

`run_pipeline` mantiene un registro ordenado de pasos y ejecuta solo los pedidos, exigiendo que existan los artefactos previos (si falta, error claro "ejecuta antes ingest"). `cli.py` usa `argparse`; `--runs-dir` por defecto `runs/`; `--steps` coma-separado; `--crop x0,y0,w,h`; tiempos y contadores en `run.log`. `write_objects` impone el esquema de §6.3 del diseño, con `neighbors` como `list<int64>` vacío y `neighbor_dist` como `list<float32>` vacío.

- [ ] **Step 4: Pasar y commitear**

Run: `uv run pytest tests/test_cli.py tests/test_tables.py -v` → PASS. **Hito 1 cumplido.**

```bash
git add -A && git commit -m "feat: CLI and pipeline writing objects.parquet"
```

---

## Hito 2 — Solape y filtrado

### Task 6: Dedupe global entre tiles

**Files:**
- Create: `src/rarezas/filtering.py`
- Test: `tests/test_dedupe.py`

**Interfaces:**
- Produces: `def dedupe(dets: pd.DataFrame, radius: float) -> pd.DataFrame` — añade `flags` con el bit `4` (solape) en las filas fusionadas.

- [ ] **Step 1: Escribir el test que falla**

```python
def test_object_on_tile_edge_detected_once(synthetic_image):
    dets = detect_all(synthetic_image, tile_grid(3000, 3000, 512, 64), load_config())
    kept = dedupe(dets, radius=3)
    assert (kept.groupby("tile_id").size().sum()) == len(kept)
    dist = np.hypot(kept.x.values[:, None] - kept.x.values[None, :],
                    kept.y.values[:, None] - kept.y.values[None, :])
    assert (dist[~np.eye(len(kept), dtype=bool)] >= 3).all()

def test_keeps_largest_and_flags_merged():
    dets = pd.DataFrame({"x": [100.0, 101.0, 100.5, 500.0], "y": [100.0, 100.0, 101.0, 500.0],
                         "npix": [10, 40, 12, 9], "flux": [1, 4, 1, 1], "tile_id": [0, 1, 1, 2]})
    kept = dedupe(dets, radius=3)
    assert len(kept) == 2
    assert kept.iloc[0].npix == 40 and kept.iloc[0].flags & 4
    assert kept.iloc[1].flags == 0
```

- [ ] **Step 2: Verificar que falla** — `uv run pytest tests/test_dedupe.py -v` → FAIL.

- [ ] **Step 3: Implementar**

Grid hash de celda `radius` (dict `(cx, cy) → índices`), vecindad 3×3, unión por componentes conexas con `npix` máximo como representante. Determinista: desempate por `(y, x, npix)`. **Va antes** del filtro de borde (con 64 px de solape un objeto que cruza el borde del tile está entero en el vecino).

- [ ] **Step 4: Pasar y commitear** — PASS; `git commit -m "feat: global cross-tile dedupe with overlap flag"`.

### Task 7: Filtros de estrellas, borde, saturación y tope

**Files:**
- Modify: `src/rarezas/filtering.py`
- Test: `tests/test_filters.py`

**Interfaces:**
- Produces: `def apply_filters(dets: pd.DataFrame, width: int, height: int, cfg: dict) -> pd.DataFrame` (solo supervivientes, con `flags` 1/2/4 y `saturation_frac`).

- [ ] **Step 1: Escribir el test que falla**

```python
def test_psf_like_point_is_dropped_and_winged_is_kept():
    cfg = load_config()
    psf = pd.DataFrame({"x": [100.], "y": [100.], "fwhm": [2.5], "flux": [7.1], "peak": [1.], "npix": [12], "tile_id": [0]})
    wing = psf.assign(flux=[40.], fwhm=[5.0])
    assert len(apply_filters(psf, 512, 512, cfg)) == 0
    assert len(apply_filters(wing, 512, 512, cfg)) == 1

def test_border_and_saturation_thresholds():
    cfg = load_config()
    edge = pd.DataFrame({"x": [4.], "y": [100.], "fwhm": [9.], "flux": [99.], "peak": [1.], "npix": [90], "tile_id": [0]})
    near = edge.assign(x=[12.])
    kept = apply_filters(pd.concat([edge, near]), 512, 512, cfg)
    assert len(kept) == 1 and kept.iloc[0].flags & 1
    sat = near.assign(x=[200.], saturation_frac=[0.07])
    assert len(apply_filters(sat, 512, 512, cfg)) == 0
    flagged = near.assign(x=[200.], saturation_frac=[0.02])
    assert apply_filters(flagged, 512, 512, cfg).iloc[0].flags & 2

def test_cap_keeps_brightest():
    cfg = load_config(); cfg["filter"]["max_objects"] = 2
    many = pd.DataFrame({"x": np.arange(200.0, 210.0), "y": [300.] * 10, "fwhm": [9.] * 10,
                         "flux": np.arange(10.), "peak": [0.01] * 10, "npix": [99] * 10, "tile_id": [0] * 10})
    out = apply_filters(many, 512, 512, cfg)
    assert list(out.flux) == [9, 8]
```

- [ ] **Step 2: Verificar que falla** — FAIL.

- [ ] **Step 3: Implementar**

`psf_fwhm` = mediana de FWHM del tile (global si < 20 objetos). Estrella si `fwhm < 1.2·psf_fwhm` **y** `flux/peak < 1.3·fwhm²`. Borde: `< 8 px` de la imagen → fuera; `8–16` → bit 1. Saturación: `saturation_frac` se calcula en `detect` por objeto (píxeles ≥ 250 / npix) — si no viene, 0; `> 0.05` → fuera; `0.01–0.05` → bit 2. Tope: ordenar por `flux` descendente, conservar `max_objects`, registrar en el log cuántos se descartaron.

- [ ] **Step 4: Pasar y commitear** — PASS; commit `feat: star, border, saturation filters and object cap`.

### Task 8: `oid` estable, esquema completo y aceptación del hito 2

**Files:**
- Modify: `src/rarezas/filtering.py`, `src/rarezas/tables.py`, `src/rarezas/pipeline.py`
- Test: `tests/test_ids.py`, `tests/test_hito2.py`

**Interfaces:**
- Produces: `def assign_oids(dets: pd.DataFrame) -> pd.DataFrame` — ordena por `(round(y), round(x))` y asigna `0..n-1`.

- [ ] **Step 1: Escribir el test que falla**

```python
def test_oids_stable_under_input_shuffle():
    base = pd.DataFrame({"x": [100.0, 500.0, 300.0], "y": [200.0, 100.0, 400.0],
                         "npix": [10, 20, 30], "flags": [0, 0, 0], "tile_id": [0, 0, 0]})
    a = assign_oids(base)
    b = assign_oids(base.sample(frac=1, random_state=1))
    pd.testing.assert_frame_equal(a.sort_values("oid").reset_index(drop=True),
                                  b.sort_values("oid").reset_index(drop=True))
    assert list(a.sort_values("oid").y) == [100.0, 200.0, 400.0]

def test_hito2_all_injected_once(synthetic_run, synthetic_scene):
    objs = read_parquet(synthetic_run.objects)
    for inj in synthetic_scene.objects:
        near = objs[((objs.x - inj.x) ** 2 + (objs.y - inj.y) ** 2) <= 9]
        assert len(near) == 1, inj.kind
    assert objs.duplicated(subset=["x", "y"]).sum() == 0
    assert not ((objs.x < 8) | (objs.y < 8) |
                (objs.x > 2992) | (objs.y > 2992)).any()
```

- [ ] **Step 2: Verificar que falla** — FAIL.

- [ ] **Step 3: Implementar**

`assign_oids` redondea a 0.1 px para ordenar y no depender del orden de detección. `pipeline.run` encadena `ingest → detect → dedupe → apply_filters → assign_oids → cutout → embed → morph → score` (los pasos que aún no existen se ignoran hasta su tarea, vía registro de pasos).

- [ ] **Step 4: Pasar y commitear** — PASS. **Hito 2 cumplido**; commit `feat: stable oids and milestone 2 acceptance`.

---

## Hito 3 — Recortes, embeddings y rareza

### Task 9: `cutout` — recorte y normalización asinh

**Files:**
- Create: `src/rarezas/cutout.py`
- Test: `tests/test_cutout.py`

**Interfaces:**
- Produces:
  - `def cutout_side(kron_radius: float, cfg: dict) -> int`
  - `def make_cutout(image: Image.Image, x: float, y: float, side: int, cfg: dict) -> Image.Image`
  - `def cutout_all(image: Path, run: RunPaths, cfg: dict) -> None` — escribe `cutouts/<oid>.png`.

- [ ] **Step 1: Escribir el test que falla**

```python
def test_side_and_border_padding():
    cfg = load_config()
    assert cutout_side(3.0, cfg) == 64 and cutout_side(40.0, cfg) == 120
    img = Image.open(synthetic_image)
    edge = make_cutout(img, 2, 2, 64, cfg)
    assert edge.size == (96, 96) and edge.mode == "RGB"

def test_asinh_is_monotonic_and_normalized():
    img = Image.new("RGB", (96, 96), (0, 0, 0))
    px = np.array(make_cutout(img, 48, 48, 64, load_config()))
    assert px.min() >= 0 and px.max() <= 255

def test_cutouts_are_deterministic(synthetic_image, tmp_path):
    run = new_run(synthetic_image, load_config(), run_id="cut", runs_dir=tmp_path / "runs")
    run.objects.parent.mkdir(parents=True, exist_ok=True)
    write_objects(pd.DataFrame({"oid": [0], "x": [1500.0], "y": [1500.0],
                                "x0": [1470], "y0": [1470], "size": [60]}), run)
    cutout_all(synthetic_image, run, load_config())
    first = (run.cutouts / "0.png").read_bytes()
    cutout_all(synthetic_image, run, load_config())
    assert (run.cutouts / "0.png").read_bytes() == first
```

- [ ] **Step 2: Verificar que falla** — FAIL.

- [ ] **Step 3: Implementar**

Lado `max(64, 3·kron_radius)`; si `kron_radius` es 0/NaN, `max(64, 3·sqrt(area/π))`. `Image.crop` con caja que puede salir de la imagen → componer sobre lienzo negro del tamaño pedido. Normalización por percentiles 0.5–99.5 del recorte, `asinh(v/0.1)/asinh(10)`, a `uint8`.

- [ ] **Step 4: Pasar y commitear** — PASS; `feat: asinh-normalized cutouts`.

### Task 10: `embed` — DINOv2 con caché por hash

**Files:**
- Create: `src/rarezas/embed.py`, `src/rarezas/cache.py`
- Test: `tests/test_embed.py`

**Interfaces:**
- Produces:
  - `class Embedder:` `__init__(model_name: str, device: str = "auto")`, `encode_batch(images: list[Image.Image]) -> np.ndarray` (N×384, float32, L2-normalizado)
  - `def embed_all(run: RunPaths, cfg: dict, embedder: Embedder | None = None) -> np.ndarray` — escribe `embeddings.npy`
  - `class EmbeddingCache:` `get(key: str) -> np.ndarray | None`, `put(key, vec)`; SQLite en `cache/embeddings.sqlite3`.
  - Doble `FakeEmbedder` en `tests/support.py`: `calls: int`, vectores deterministas desde el hash, mismo contrato que `Embedder`.

- [ ] **Step 1: Escribir el test que falla**

```python
def test_shape_and_unit_norm(fake_embedder, synthetic_run):
    vectors = embed_all(synthetic_run, load_config(), embedder=fake_embedder)
    n = len(read_parquet(synthetic_run.objects))
    assert vectors.shape == (n, 384) and vectors.dtype == np.float32
    assert np.allclose(np.linalg.norm(vectors, axis=1), 1.0, atol=1e-5)

def test_cache_avoids_recompute(fake_embedder, synthetic_run, tmp_path):
    cfg = load_config(); cfg["paths"]["cache"] = str(tmp_path / "cache")
    embed_all(synthetic_run, cfg, embedder=fake_embedder)
    calls = fake_embedder.calls
    embed_all(synthetic_run, cfg, embedder=fake_embedder)
    assert fake_embedder.calls == calls

def test_cache_key_includes_model_name():
    cache = EmbeddingCache(tmp_path / "c.sqlite3")
    cache.put("dinov2-small:abc", np.ones(384, dtype=np.float32))
    assert cache.get("dinov2-small:abc") is not None
    assert cache.get("dinov2-base:abc") is None
```

`fake_embedder` es un doble que devuelve vectores deterministas derivados del hash del PNG y cuenta llamadas; el test real contra DINOv2 es la fixture `synthetic_run` de integración (Task 13).

- [ ] **Step 2: Verificar que falla** — FAIL.

- [ ] **Step 3: Implementar**

`Dinov2Model.from_pretrained` + `AutoImageProcessor`; entrada 224×224; `last_hidden_state[:, 0, :]` (CLS); `torch.no_grad`; lotes de 128; MPS si `torch.backends.mps.is_available()` y `device="auto"`. Clave de caché `sha256(contenido del PNG)` ya escrita por `cutout_all`, más el nombre del modelo. El paso cierra el modelo (`del`, `torch.mps.empty_cache()`) antes de devolver, para que el LLM quepa después.

- [ ] **Step 4: Pasar y commitear** — PASS; `feat: DINOv2 embeddings with sqlite cache`.

### Task 11: `morph` — concentración, asimetría, suavidad y color

**Files:**
- Create: `src/rarezas/morph.py`
- Test: `tests/test_morph.py`

**Interfaces:**
- Produces:
  - `def concentration(flux_by_radius: np.ndarray) -> float` (C = 5·log10(r80/r20))
  - `def asymmetry(img: np.ndarray, mask: np.ndarray) -> float`
  - `def smoothness(img: np.ndarray, mask: np.ndarray) -> float`
  - `def morph_all(image: Path, run: RunPaths, cfg: dict) -> pd.DataFrame` (`oid, C, A, S, color_index`)

- [ ] **Step 1: Escribir el test que falla**

```python
def test_concentration_grows_with_compactness():
    wide = np.exp(-np.arange(20) ** 2 / 200.0)
    tight = np.exp(-np.arange(20) ** 2 / 8.0)
    assert concentration(tight) > concentration(wide)

def test_asymmetry_flags_lopsided_object():
    disk = np.zeros((64, 64)); yy, xx = np.mgrid[:64, :64]
    disk[(xx - 32) ** 2 + (yy - 32) ** 2 < 100] = 1.0
    mask = disk > 0
    lopsided = disk.copy(); lopsided[20:44, 40:56] += 0.8
    assert asymmetry(lopsided, mask) > asymmetry(disk, mask) > 0.0

def test_smoothness_lower_for_smooth_object():
    yy, xx = np.mgrid[:64, :64]
    smooth = np.exp(-((xx - 32) ** 2 + (yy - 32) ** 2) / 80.0)
    noisy = smooth + np.random.default_rng(0).normal(0, 0.2, (64, 64))
    mask = smooth > 0.05
    assert smoothness(noisy, mask) > smoothness(smooth, mask)

def test_morph_matches_rows_and_color_sign(synthetic_run, synthetic_scene):
    out = morph_all(synthetic_image, synthetic_run, load_config())
    objs = read_parquet(synthetic_run.objects)
    assert len(out) == len(objs) and out.oid.equals(objs.oid)
    assert out.C.notna().all() and out.A.between(0, 2).all()
    oid_by_injected = {o.kind: nearest_objects(objs, [o])[0].oid for o in synthetic_scene.objects}
    red = [oid_by_injected[o.kind] for o in synthetic_scene.objects if o.color == "rojo"]
    blue = [oid_by_injected[o.kind] for o in synthetic_scene.objects if o.color == "azul"]
    assert out.set_index("oid").loc[red, "color_index"].mean() > 0
    assert out.set_index("oid").loc[blue, "color_index"].mean() < 0
```

- [ ] **Step 2: Verificar que falla** — FAIL.

- [ ] **Step 3: Implementar**

Abre la imagen **una vez**; por objeto, caja `x0,y0,size` con 8 px de margen; `sep.Background` local y resta; máscara `I > 1.5·rms`; píxeles float. `C` ordenando por radio y buscando los radios que acumulan 20 % y 80 % del flujo. `A` con la imagen rotada 180° alrededor del centro del recorte. `S` con `scipy.ndimage.uniform_filter(size=3)`. `color_index` sobre R y B originales. Los valores se fusionan con `objects.parquet` por `oid`.

- [ ] **Step 4: Pasar y commitear** — PASS; `feat: classical morphology metrics`.

### Task 12: `score` — LOF, IsolationForest y morfología

**Files:**
- Create: `src/rarezas/score.py`
- Test: `tests/test_score.py`

**Interfaces:**
- Produces:
  - `def robust_z(values: np.ndarray) -> np.ndarray`
  - `def rank_normalize(values: np.ndarray) -> np.ndarray`
  - `def score_all(objects: pd.DataFrame, embeddings: np.ndarray, cfg: dict) -> pd.DataFrame` — añade `s_lof, s_iso, s_morph, score, neighbors, neighbor_dist`, **conservando el orden de filas de entrada**.
  - Helpers de test en `tests/support.py`: `make_objects(n)` (DataFrame con oids `0..n-1` y morfología plausible) y `nearest_objects(objs, injected)` (oid detectado más cercano a cada inyectado).

- [ ] **Step 1: Escribir el test que falla**

```python
def test_planted_outlier_scores_high():
    rng = np.random.default_rng(0)
    cluster = rng.normal(0, 1, (200, 12))
    x = np.vstack([cluster, np.full((1, 12), 9.0)])
    objs = make_objects(201).assign(C=1.0, A=0.5, S=0.2, ellipticity=0.0)
    out = score_all(objs, x, load_config())
    assert out.score.iloc[-1] == out.score.max()
    assert out.s_lof.iloc[-1] == pytest.approx(1.0)

def test_degenerate_populations():
    cfg = load_config()
    for n in (3, 8, 50):
        out = score_all(make_objects(n), np.random.default_rng(0).normal(size=(n, 12)), cfg)
        assert out.score.notna().all() and out.score.between(0, 1).all()
    flat = make_objects(30).assign(C=1.0, A=0.5, S=0.2, ellipticity=0.0)  # MAD = 0
    out = score_all(flat, np.random.default_rng(0).normal(size=(30, 12)), cfg)
    assert np.isfinite(out.s_morph).all()

def test_weights_and_normalization():
    cfg = load_config()
    out = score_all(make_objects(120), np.random.default_rng(1).normal(size=(120, 12)), cfg)
    assert np.allclose(out.score, 0.4 * out.s_lof + 0.4 * out.s_iso + 0.2 * out.s_morph, atol=1e-6)
    for col in ("s_lof", "s_iso", "s_morph"):
        assert out[col].between(0, 1).all()
    assert len(out.neighbors.iloc[0]) == 8 and len(out.neighbor_dist.iloc[0]) == 8
    assert out.oid.iloc[0] not in out.neighbors.iloc[0]

def test_deterministic():
    X = np.random.default_rng(3).normal(size=(150, 12))
    a = score_all(make_objects(150), X, load_config())
    b = score_all(make_objects(150), X, load_config())
    pd.testing.assert_series_equal(a.score, b.score)
    pd.testing.assert_series_equal(a.s_iso, b.s_iso)
```

- [ ] **Step 2: Verificar que falla** — FAIL.

- [ ] **Step 3: Implementar**

`k = min(cfg.lof_k, n - 1)`; `LocalOutlierFactor(n_neighbors=k, metric="cosine")`, anomalía `-score_samples`; PCA `min(32, n-1, dims)` con `random_state=42`; `IsolationForest(n_estimators=200, random_state=42)`; `robust_z` con `MAD` y suelo `1e-6`; `s_morph` crudo = `max |z|` sobre `C, A, S, ellipticity`; `rank_normalize` con `scipy.stats.rankdata(method="average")/(n-1)` y `0` si `n == 1`; vecinos con `NearestNeighbors(n_neighbors=min(9, n), metric="cosine")`. Desempate de score por `oid` ascendente.

- [ ] **Step 4: Pasar y commitear** — PASS; `feat: rarity score from LOF, IsolationForest and morphology`.

### Task 13: Integración del pipeline, tiempo/memoria y aceptación del hito 3

**Files:**
- Modify: `src/rarezas/pipeline.py`
- Test: `tests/test_pipeline_e2e.py`

**Interfaces:**
- Produce: `run_pipeline` completo; `run.log` con `step, seconds, rss_mb, n_objects`.

- [ ] **Step 1: Escribir el test que falla**

```python
@pytest.mark.slow
def test_injected_objects_in_top_5_percent(synthetic_run, synthetic_scene):
    objs = read_parquet(synthetic_run.objects)
    top = set(objs.nlargest(max(1, int(len(objs) * 0.05)), "score").oid)
    hits = {o.oid for o in nearest_objects(objs, synthetic_scene.objects)} & top
    assert len(hits) >= 6  # de 8 inyectados, ≥ 75 %

@pytest.mark.slow
def test_ranking_reproducible(tmp_path, synthetic_image):
    cfg = load_config(); cfg["embed"]["device"] = "cpu"
    a = run_pipeline(synthetic_image, cfg, run_id="rep1", runs_dir=tmp_path)
    b = run_pipeline(synthetic_image, cfg, run_id="rep2", runs_dir=tmp_path)
    sa = read_parquet(a.objects)[["oid", "score"]].sort_values("oid").reset_index(drop=True)
    sb = read_parquet(b.objects)[["oid", "score"]].sort_values("oid").reset_index(drop=True)
    pd.testing.assert_frame_equal(sa, sb, atol=1e-5)

@pytest.mark.slow
def test_run_log_records_cost(synthetic_run):
    log = pd.read_csv(synthetic_run.log)
    assert {"step", "seconds", "rss_mb"} <= set(log.columns)
    assert log.seconds.sum() < 1800 and log.rss_mb.max() < 16384
```

- [ ] **Step 2: Verificar que falla** — FAIL (o el test de top 5 % falla por puntuación incompleta).

- [ ] **Step 3: Implementar y calibrar**

Encadenar todos los pasos; medir `time.perf_counter` y `resource.getrusage(resource.RUSAGE_SELF).ru_maxrss` (en macOS viene en bytes; normalizar a MB) por paso. Si el top 5 % falla, la palanca permitida es el **calibrado de umbrales** (`filter.star_*`, `cutout.asinh_a`), nunca tocar los pesos ni normalizar con la verdad sintética. Anotar en `run.log` los valores usados.

- [ ] **Step 4: Pasar y commitear**

Run: `uv run pytest tests/test_pipeline_e2e.py -v -m slow` → PASS. **Hito 3 cumplido**, con tiempo y RSS medidos.

```bash
git add -A && git commit -m "feat: full pipeline, cost logging and milestone 3 acceptance"
```

---

## Hito 4 — Imagen real (puerta de decisión)

### Task 14: `rarezas report` — hoja de contactos del top N

**Files:**
- Create: `src/rarezas/report.py`; Modify: `src/rarezas/cli.py`
- Test: `tests/test_report.py`

**Interfaces:**
- Produces: `def contact_sheet(run: RunPaths, top: int, out: Path) -> Path` — rejilla PNG de 5 columnas con recorte, `oid`, `score`; escribe también `<out>.csv`. El CLI `rarezas report --run <id> --top N [--out PATH]` usa por defecto `<run.root>/top<N>.png`.

- [ ] **Step 1: Escribir el test que falla**

```python
def test_sheet_has_top_n_in_score_order(synthetic_run, tmp_path):
    out = contact_sheet(synthetic_run, top=10, out=tmp_path / "top.png")
    img = Image.open(out); assert img.size == (5 * 120, 2 * 130)
    rows = pd.read_csv(tmp_path / "top.csv")
    assert list(rows.oid) == list(read_parquet(synthetic_run.objects).nlargest(10, "score").oid)
    assert rows.score.is_monotonic_decreasing
```

- [ ] **Step 2: Verificar que falla**

Run: `uv run pytest tests/test_report.py -v` → FAIL.

- [ ] **Step 3: Implementar**

Con PIL: lienzo de `5×120` × `ceil(top/5)×130`, cada celda con el PNG 96×96 escalado a 112, `oid` y `score` con dos decimales debajo, `ImageDraw.text` con fuente por defecto. CSV con `oid, score, x, y, flags`. Orden: `nlargest(top, "score")`, desempate por `oid`.

- [ ] **Step 4: Pasar y commitear**

Run: `uv run pytest tests/test_report.py -v` → PASS.

```bash
git add -A && git commit -m "feat: top-N contact sheet report"
```

### Task 15: Corrida sobre Fornax A y revisión manual (sin código)

- [ ] **Step 1: Descargar y recortar**

Descargar el JPG de 12 000 × 7 928 desde `https://roman.ipac.caltech.edu/image/roman20261207e` a `data/fornax_a_12000.jpg`.

```bash
uv run rarezas run --image data/fornax_a_12000.jpg --crop 4000,1964,4000,4000 --run-id fornax-a
uv run rarezas report --run runs/fornax-a --top 50
```

- [ ] **Step 2: Revisar y anotar**

Abrir `runs/fornax-a/top50.png` y anotar en `docs/reviews/fornax-a.md` una fila por objeto: `oid`, `score`, qué se ve, interesante sí/no, y si es artefacto. Criterio: ≥ 10 de 50 "sí".

- [ ] **Step 3: Decidir la puerta**

Si no se alcanza, **no se avanza al hito 5**: se revisan filtrado y normalización (`star_*`, `asinh_a`, `max_objects`) y se repite Task 15, como manda el spec. Registrar la decisión en el mismo fichero.

- [ ] **Step 4: Commit** del informe (los artefactos de `runs/` están ignorados).

---

## Hito 5 — Consultas en lenguaje natural

### Task 16: `LLMProvider`, extracción de JSON, `openai_compat` y registro

**Files:**
- Create: `src/rarezas/llm/__init__.py`, `base.py`, `prompts.py`, `openai_compat.py`, `registry.py`, `tests/support.py`
- Test: `tests/test_llm_base.py`, `tests/test_openai_compat.py`

**Interfaces:**
- Produces:
  - `class ProviderError(Exception)`, `FilterError`, `QueryError`, `ExplainError`
  - `class LLMProvider(Protocol): name: str; model: str; generate_structured(system, user, schema) -> dict; generate_text(system, user, max_words) -> str`
  - `def extract_json(text: str) -> dict` — tolera cercas ```json, prefijos y texto posterior; busca el primer objeto balanceado; `ProviderError` si no hay.
  - `def make_provider(cfg: dict, provider_name: str | None = None, model: str | None = None) -> LLMProvider`
  - `class OpenAICompatProvider:` `__init__(base_url: str, model: str, timeout_s: int = 120, api_key_env: str | None = None)`
  - `def record_call(results_dir: Path, **row) -> None` — JSONL `{ts, provider, model, kind, latency_s, ok, error, payload_sha256}`
  - `FakeProvider` en `tests/support.py` con `responses: list[str | dict]`, `calls: int`, `delay_s: float`; `RaisingProvider` que lanza `ProviderError("no se pudo conectar con el modelo")`.

- [ ] **Step 1: Escribir el test que falla**

```python
@pytest.mark.parametrize("text", [
    '{"order_by":"score","limit":20}',
    '```json\n{"order_by":"score","limit":20}\n```',
    'Claro, aquí está:\n{"order_by":"score","limit":20}\nEspero que sirva.',
    '{"order_by":"score","limit":20,"region":{"x":[0,0.5],"y":[0,1]}}',
])
def test_extract_json_tolerates_wrapping(text):
    assert extract_json(text)["limit"] == 20

def test_extract_json_raises_without_json():
    with pytest.raises(ProviderError):
        extract_json("No puedo ayudarte con eso.")

def test_openai_compat_payload_and_errors(httpx_mock):
    httpx_mock.add_response(json={"choices": [{"message": {"content": '{"ok":true}'}}]})
    provider = OpenAICompatProvider(base_url="http://x/v1", model="llama3.2:3b", timeout_s=5)
    assert provider.generate_structured("s", "u", FILTER_SCHEMA) == {"ok": True}
    sent = json.loads(httpx_mock.get_requests()[0].content)
    assert sent["model"] == "llama3.2:3b" and sent["temperature"] == 0
    assert sent["response_format"]["json_schema"]["schema"] == FILTER_SCHEMA

def test_openai_compat_connection_error_is_provider_error(httpx_mock):
    httpx_mock.add_exception(httpx.ConnectError("down"))
    with pytest.raises(ProviderError, match="no se pudo conectar"):
        OpenAICompatProvider("http://x/v1", "m", 1).generate_text("s", "u", 80)

def test_missing_api_key_env_is_explicit(monkeypatch):
    monkeypatch.delenv("MY_KEY", raising=False)
    provider = OpenAICompatProvider("http://x/v1", "m", 5, api_key_env="MY_KEY")
    with pytest.raises(ProviderError, match="MY_KEY"):
        provider.generate_text("s", "u", 80)

def test_calls_are_logged(tmp_path):
    provider = FakeProvider(["hola"]); provider.generate_text("s", "u", 80)
    record_call(tmp_path, provider="fake", model="m", kind="text", latency_s=0.1, ok=True)
    row = json.loads((next(tmp_path.glob("*.jsonl"))).read_text().splitlines()[0])
    assert row["provider"] == "fake" and row["ok"] is True
```

- [ ] **Step 2: Verificar que falla** — FAIL.

- [ ] **Step 3: Implementar**

`OpenAICompatProvider` con `httpx.Client(timeout=...)`; `POST {base_url}/chat/completions`; `messages=[system, user]`; `temperature=0`; `response_format` con `json_schema` y fallback en cascada a `json_object` y luego a prompt-only ante 400; errores HTTP, de red y clave de entorno ausente → `ProviderError` con mensaje en español. `generate_text` recorta a `max_words` palabras si el modelo se pasa. `make_provider` lee `cfg["llm"]` y compone el proveedor; `api_key_env` solo se pasa como **nombre**.

- [ ] **Step 4: Pasar y commitear** — `uv add --dev pytest-httpx`; PASS; `feat: LLM provider protocol, JSON extraction and openai_compat`.

### Task 17: Esquema de filtros, vocabulario y ejecución con lista blanca

**Files:**
- Create: `src/rarezas/llm/schema.py`, `src/rarezas/llm/execute.py`
- Test: `tests/test_filter_schema.py`

**Interfaces:**
- Produces:
  - `FILTER_SCHEMA: dict` (JSON Schema enviado al modelo; numéricos admiten `"vocab:..."`)
  - `def canon_word(s: str) -> str` — NFKD, sin acentos, minúsculas, espacios → `_`.
  - `def parse_filter(raw: dict, vocab: dict) -> dict` — devuelve el filtro resuelto y validado.
  - `def describe(filt: dict) -> str` — frase en español **sin** el prefijo "Interpretado como:" (lo añade la app). Formato fijo, testeado.
  - `def execute(filt: dict, objects: pd.DataFrame, embeddings: np.ndarray, cfg: dict) -> pd.DataFrame` — usa `cfg["image"]["width"|"height"]` para convertir `region` de fracciones a píxeles.
  - Fixture `VOCAB` en `tests/conftest.py`: `yaml.safe_load(config/vocab.yaml)`. Fixtures `objects_fixture`, `embeddings_fixture` y `cfg_fixture` (60 objetos con morfología variada, vectores deterministas y una config con `image.width/height`): sin ellas los filtros de `region` no tienen contra qué convertir.

- [ ] **Step 1: Escribir el test que falla**

```python
def test_unknown_field_never_reaches_execution():
    with pytest.raises(FilterError, match="order_by"):
        parse_filter({"sort_by": "score", "limit": 10}, VOCAB)

def test_vocab_is_resolved_and_accent_insensitive():
    f = parse_filter({"ellipticity_min": "vocab:alargada", "A_min": "vocab:asimetrica"}, VOCAB)
    assert f["ellipticity_min"] == 0.45 and f["A_min"] == 0.60
    assert parse_filter({"ellipticity_min": "vocab:ALARGÁDA"}, VOCAB)["ellipticity_min"] == 0.45
    with pytest.raises(FilterError):
        parse_filter({"A_min": "vocab:alargada"}, VOCAB)  # la palabra no define A

def test_bounds_range_and_clarify():
    for bad in ({"limit": 0}, {"score_min": 1.5}, {"ellipticity_min": 0.8, "ellipticity_max": 0.2},
                {"region": {"x": [0.9, 0.1], "y": [0, 1]}}, {"color": "verde"}):
        with pytest.raises(FilterError):
            parse_filter(bad, VOCAB)
    assert parse_filter({"clarify": "¿Qué entiendes por raro?"}, VOCAB)["clarify"]

def test_execute_filters_and_orders(objects_fixture, embeddings_fixture, cfg_fixture):
    out = execute({"order_by": "score", "limit": 3}, objects_fixture, embeddings_fixture, cfg_fixture)
    assert len(out) == 3 and out.score.is_monotonic_decreasing
    out = execute({"region": {"x": [0, 0.5], "y": [0, 1]}, "limit": 100},
                  objects_fixture, embeddings_fixture, cfg_fixture)
    assert (out.x < cfg_fixture["image"]["width"] / 2 + 1).all()

def test_similar_to_recomputes_beyond_stored_neighbors(objects_fixture, embeddings_fixture, cfg_fixture):
    out = execute({"similar_to": int(objects_fixture.oid.iloc[0]), "limit": 20},
                  objects_fixture, embeddings_fixture, cfg_fixture)
    assert len(out) == 20 and int(objects_fixture.oid.iloc[0]) not in set(out.oid)

def test_describe_is_deterministic():
    f = parse_filter({"order_by": "score", "limit": 20, "ellipticity_min": "vocab:alargada"}, VOCAB)
    assert describe(f) == "las 20 más raras con elipticidad ≥ 0,45"
```

- [ ] **Step 2: Verificar que falla** — FAIL.

- [ ] **Step 3: Implementar**

`parse_filter` recorre **solo** las claves de la lista blanca (`order_by, limit, score_min, ellipticity_min|max, C_min|max, A_min|max, S_min|max, color, region, similar_to, clarify`), resuelve vocab por campo, valida rangos y tipos, y devuelve un dict canónico con valores float. `execute` construye la máscara con nombres de columna literales del código (nunca `eval`/`query`), ordena por columna blanca y aplica `limit`; `similar_to` recalcula coseno contra `embeddings` (excluye el propio oid) y añade la columna `distance`. `describe` compone, siempre con el mismo orden: `"las {limit} más raras"` (o `"los {limit} objetos"` con otro `order_by`), luego `" con "` y las condiciones en el orden del esquema (`score ≥`, `elipticidad entre`, `C ≥`, …), con coma decimal y dos decimales significativos (`f"{x:g}"`). Sin condiciones: `"las {limit} más raras"`.

- [ ] **Step 4: Pasar y commitear** — PASS; `feat: validated filter schema, vocab and whitelisted execution`.

### Task 18: Flujo de consulta con un reintento

**Files:**
- Create: `src/rarezas/llm/query.py`
- Test: `tests/test_query.py`

**Interfaces:**
- Produces:
  - `@dataclass class QueryResult: interpreted: str; filt: dict; rows: pd.DataFrame; attempts: int; clarify: str | None`
  - `def answer(text: str, provider: LLMProvider, objects, embeddings, vocab, cfg, results_dir: Path) -> QueryResult`
  - En los tests, `EMB` y `CFG` son las fixtures `embeddings_fixture` y `load_config()` importadas a nivel de módulo; `tmp_path` es el directorio de `results/`.

- [ ] **Step 1: Escribir el test que falla**

```python
def test_invalid_then_valid_retries_once(objects_fixture):
    provider = FakeProvider(['{"sort_by":"score"}', '{"order_by":"score","limit":5}'])
    res = answer("las 5 más raras", provider, objects_fixture, EMB, VOCAB, CFG, tmp_path)
    assert res.attempts == 2 and len(res.rows) == 5
    assert provider.calls == 2

def test_two_failures_raise_query_error(objects_fixture):
    provider = FakeProvider(['{"sort_by":"score"}', '{"nope":1}'])
    with pytest.raises(QueryError, match="no se pudo interpretar"):
        answer("x", provider, objects_fixture, EMB, VOCAB, CFG, tmp_path)

def test_clarify_does_not_execute(objects_fixture, monkeypatch):
    spy = monkeypatch.setattr("rarezas.llm.query.execute", boom)
    provider = FakeProvider(['{"clarify":"¿Rareza global o local?"}'])
    res = answer("busca cosas raras", provider, objects_fixture, EMB, VOCAB, CFG, tmp_path)
    assert res.clarify and len(res.rows) == 0

def test_every_attempt_is_logged(objects_fixture, tmp_path):
    provider = FakeProvider(['{"sort_by":"score"}', '{"order_by":"score","limit":5}'])
    answer("x", provider, objects_fixture, EMB, VOCAB, CFG, tmp_path)
    rows = [json.loads(l) for l in next(tmp_path.glob("*.jsonl")).read_text().splitlines()]
    assert len(rows) == 2 and rows[0]["ok"] is False
```

- [ ] **Step 2: Verificar que falla** — FAIL.

- [ ] **Step 3: Implementar**

Prompt `QUERY_SYSTEM` con el esquema, tres ejemplos (simple, `vocab:`, `similar_to`) y la regla de aclarar. Llamada → `extract_json` → `parse_filter` → `execute`; en fallo, segunda llamada con `f"Tu respuesta falló la validación: {error}. Devuelve solo el JSON corregido."`; si falla, `QueryError`. Cada intento llama a `record_call`.

- [ ] **Step 4: Pasar y commitear** — PASS; `feat: natural-language query flow with one retry`.

### Task 19: Corpus de 20 consultas y `rarezas eval`

**Files:**
- Create: `config/queries.yaml`, `src/rarezas/eval.py`; Modify: `src/rarezas/cli.py`
- Test: `tests/test_eval.py`

**Interfaces:**
- Produces:
  - `def load_queries(path: Path, top_oid: int | None = None) -> list[dict]` (sustituye `{{top_oid}}`)
  - `def canonical(filt: dict) -> dict` — normaliza para comparar (ver §7.5 del diseño).
  - `def matches(expected: dict, got: dict) -> bool`
  - `def eval_queries(run: RunPaths, provider, cfg, results_dir: Path) -> dict` → `{total, correct, rows}` y escribe JSONL.
  - `def planned_calls(queries: list[dict]) -> int` — `2 × len(queries)` (cada consulta puede reintentar una vez).
  - `tests/support.py`: `ScriptedEvalProvider` (devuelve el `expected` canónico de cada consulta en orden, o un filtro erróneo si se le pide) y la fixture `run_fixture` (ejecución sintética completa).

- [ ] **Step 1: Escribir el test que falla**

```python
def test_corpus_shape_and_coverage():
    qs = load_queries(Path("config/queries.yaml"), top_oid=42)
    assert len(qs) == 20
    kinds = Counter(q["kind"] for q in qs)
    assert kinds["clarify"] == 2 and kinds["similar_to"] == 2 and kinds["vocab"] == 4
    assert all(q["text"] and q["expected"] for q in qs)

def test_canonical_rules():
    assert matches({"score_min": 0.5, "order_by": "score", "limit": 10},
                   {"limit": 10, "order_by": "score", "score_min": 0.5000000001})
    assert not matches({"order_by": "score", "limit": 10},
                       {"order_by": "score", "limit": 10, "score_min": 0.5})
    assert matches({"clarify": True}, {"clarify": "¿Cuál de las dos?"})

def test_eval_reports_all_queries(objects_fixture, tmp_path):
    provider = ScriptedEvalProvider()
    rep = eval_queries(run_fixture, provider, CFG, tmp_path)
    assert rep["total"] == 20 and 0 <= rep["correct"] <= 20
    lines = next(tmp_path.glob("*.jsonl")).read_text().splitlines()
    assert len(lines) == 20
    assert {"query", "expected", "got", "ok", "latency_s", "provider", "model"} <= set(json.loads(lines[0]))

def test_announces_call_count_before_running(capsys, run_fixture, tmp_path):
    assert planned_calls(load_queries(Path("config/queries.yaml"), top_oid=1)) == 40
    assert main(["eval", "--run", str(run_fixture.root), "--dry-run",
                 "--results-dir", str(tmp_path)]) == 0
    assert "40 llamadas" in capsys.readouterr().out
    assert not list(tmp_path.glob("*.jsonl"))
```

- [ ] **Step 2: Verificar que falla** — FAIL.

- [ ] **Step 3: Implementar**

`queries.yaml`, 20 entradas con `text`, `expected`, `kind` y la mezcla de §7.5. Las dos ambiguas: "busca algo raro" y "muéstrame lo interesante" → `{"clarify": true}`. Las de `similar_to` usan `"similar_to": "{{top_oid}}"` y `limit: 20`. `eval_queries` ejecuta **sin reintento adicional** (el reintento ya está en `answer`) y con `FakeProvider` en tests; contra un proveedor real tarda lo que tarde. CLI: `rarezas eval --run runs/fornax-a --provider openai_compat --model llama3.2:3b [--dry-run] [--results-dir results]`; `--dry-run` imprime "Se harán hasta 40 llamadas (20 consultas × hasta 2 intentos)" y no llama a nadie.

- [ ] **Step 4: Pasar y commitear** — PASS; `feat: 20-query eval corpus and command`.

- [ ] **Step 5: Medir contra el modelo por defecto**

Con Ollama levantado: `uv run rarezas eval --run runs/fornax-a --provider openai_compat --model llama3.2:3b`. Anotar aciertos/20 y latencia media en `results/`. **Hito 5 cumplido** si ≥ 18 y 0 campos fuera del esquema; si no, se ajustan solo los few-shots del prompt y se repite.

```bash
git add -A && git commit -m "test: record default-model eval results"
```

### Task 20: Proveedor `opencode` y catálogo de modelos

**Files:**
- Create: `src/rarezas/llm/opencode.py`, `src/rarezas/llm/catalog.py`
- Test: `tests/test_opencode.py`, `tests/test_catalog.py`

**Interfaces:**
- Produces:
  - `class OpenCodeProvider:` `__init__(model: str, timeout_s: int = 120, binary: str = "opencode")`; cumple `LLMProvider`.
  - `ENV_CLEAN` — entorno sin `ANTHROPIC_API_KEY` ni equivalentes.
  - `def list_models(provider_name: str, cfg: dict) -> list[str]`
  - `tests/support.py`: `write_fake_opencode(tmp_path, stdout="", stderr="", exit_code=0) -> Path` — escribe un script ejecutable que añade a `<script>.log` las líneas `argv=...` y `cwd=...` y emite la salida pedida.

- [ ] **Step 1: Escribir el test que falla**

```python
def test_opencode_runs_in_empty_temp_dir_without_tools(tmp_path):
    fake = write_fake_opencode(tmp_path, stdout='{"order_by":"score","limit":3}')
    provider = OpenCodeProvider(model="github-copilot/claude-sonnet-5", timeout_s=10, binary=str(fake))
    assert provider.generate_structured("s", "u", FILTER_SCHEMA)["limit"] == 3
    log = Path(str(fake) + ".log").read_text()
    assert "--model github-copilot/claude-sonnet-5" in log and "--auto" not in log
    cwd = [l for l in log.splitlines() if l.startswith("cwd=")][0].removeprefix("cwd=")
    assert str(Path.cwd()) != cwd and Path(cwd).name.startswith("tmp")

def test_opencode_strips_code_fence_and_reports_failure(tmp_path):
    fake = write_fake_opencode(tmp_path, stdout="```json\n{\"a\":1}\n```\nlisto")
    assert OpenCodeProvider("m", 10, str(fake)).generate_structured("s", "u", FILTER_SCHEMA) == {"a": 1}
    failing = write_fake_opencode(tmp_path, exit_code=2, stderr="model not found")
    with pytest.raises(ProviderError, match="model not found"):
        OpenCodeProvider("m", 10, str(failing)).generate_structured("s", "u", FILTER_SCHEMA)

def test_catalog_falls_back_quietly(monkeypatch):
    monkeypatch.setattr(httpx, "get", raise_connect_error)
    assert list_models("openai_compat", load_config()) == []
    assert list_models("opencode", load_config()) == []
```

- [ ] **Step 2: Verificar que falla** — FAIL.

- [ ] **Step 3: Implementar**

`subprocess.run(["opencode", "run", "--model", model, "--format", "json", prompt], cwd=tempdir, env=limpio, capture_output=True, timeout=...)`; el directorio temporal se crea con `tempfile.mkdtemp()` y está **vacío**; sin `--auto`. Prompt = system + user + "Responde solo con JSON.". Extracción con `extract_json`. Salida no-cero o timeout → `ProviderError` con la última línea de stderr. `list_models`: `GET {base_url}/models` para `openai_compat` (ids); `opencode models` y parseo de `provider/model` por línea para `opencode`; cualquier fallo devuelve `[]` sin excepción.

- [ ] **Step 4: Pasar y commitear** — PASS; `feat: opencode provider and model catalog`.

---

## Hito 6 — Explicaciones

### Task 21: Payload de ficha, prompt, chequeo numérico y caché

**Files:**
- Create: `src/rarezas/llm/explain.py`; Modify: `src/rarezas/cli.py`
- Test: `tests/test_explain.py`

**Interfaces:**
- Produces:
  - `def build_payload(row: pd.Series, objects: pd.DataFrame) -> dict`
  - `def unsupported_numbers(text: str, payload: dict) -> list[str]`
  - `def explain(oid: int, run: RunPaths, provider, cfg, results_dir: Path) -> str`
  - `def eval_explanations(run: RunPaths, provider, cfg, results_dir: Path, top: int = 20) -> Path` — genera para el top 20 y escribe `results/<run>-explanations.md`; el CLI lo expone como `rarezas eval --run <id> --explanations`.
  - Caché en `explanations.parquet` (`oid, text, provider, model, input_hash, created_at`).
  - `tests/support.py`: fixture `row_fixture` (fila de `objects.parquet` con vecinos), `GOOD_TEXT` (≤ 80 palabras, cita `0,97` y `0,72`, sin clasificar) y `GOOD_JSON`.

- [ ] **Step 1: Escribir el test que falla**

```python
def test_payload_contains_only_ficha_data(row_fixture, objects_fixture):
    p = build_payload(row_fixture, objects_fixture)
    assert set(p) == {"oid", "score", "s_lof", "s_iso", "s_morph", "morph_deviation",
                      "neighbors", "flags", "area", "ellipticity", "color"}
    assert len(p["neighbors"]) == 3 and len(p["morph_deviation"]) == 2
    assert "image" not in json.dumps(p).lower()

def test_unsupported_numbers_detects_invention(row_fixture, objects_fixture):
    p = build_payload(row_fixture, objects_fixture)
    assert unsupported_numbers("Su puntuación es 0,97 y su A es 0,72.", p) == []
    assert unsupported_numbers("Tiene 17 brazos espirales.", p) == ["17"]

def test_hallucinated_number_retries_then_fails(synthetic_run):
    provider = FakeProvider(["Tiene 3 núcleos y 0,97 de rareza."] * 2)
    with pytest.raises(ExplainError, match="no se pudo generar"):
        explain(0, synthetic_run, provider, load_config(), tmp_path)
    assert provider.calls == 2

def test_good_explanation_is_cached(synthetic_run):
    provider = FakeProvider([GOOD_TEXT])
    first = explain(0, synthetic_run, provider, load_config(), tmp_path)
    second = explain(0, synthetic_run, provider, load_config(), tmp_path)
    assert first == second and provider.calls == 1
    df = read_parquet(synthetic_run.explanations)
    assert df.iloc[0].provider == provider.name and len(df.iloc[0].input_hash) == 64

def test_word_limit_retries_once(synthetic_run):
    provider = FakeProvider(["palabra " * 200, GOOD_TEXT])
    assert len(explain(0, synthetic_run, provider, load_config(), tmp_path).split()) <= 80
    assert provider.calls == 2
```

- [ ] **Step 2: Verificar que falla** — FAIL.

- [ ] **Step 3: Implementar**

Payload con `morph_deviation` = los dos `|robust_z|` mayores (recalculados desde la población) y `neighbors` = 3 primeros con `oid` y `distance`; `flags` como lista de palabras (`borde`, `saturado`, `solape`). `EXPLAIN_SYSTEM`: máximo 80 palabras, español, tres partes, "podría", prohibido clasificar, cita solo cifras del JSON. Validación: ≤ 80 palabras, ≥ 40 palabras (evita respuestas vacías), y `unsupported_numbers` (regex de números; se acepta si coincide con un valor del payload con 2 decimales o con `valor×100`). Reintento con el motivo exacto. Los números que fallan dos veces → `ExplainError`, sin escribir nada.

`eval_explanations` escribe un markdown con, por objeto: encabezado `## oid <n> — score <s>`, la tabla de la ficha (parámetros, z robusta, 3 vecinos con distancia, flags) y el texto generado; deja el hueco `**Revisión:**` vacío para anotar a mano.

- [ ] **Step 4: Pasar y commitear** — PASS; `feat: grounded explanations with cache`.

### Task 22: Revisión de 20 explicaciones (sin código)

- [ ] **Step 1:** `uv run rarezas eval --run runs/fornax-a --explanations` (el flag se implementa en Task 21: genera para el top 20 y escribe `results/fornax-a-explanations.md`).
- [ ] **Step 2:** Copiar ese markdown a `docs/reviews/fornax-a-explanations.md` y revisar una por una contra la ficha: ¿afirma algo que no está? ¿clasifica? Anotar al lado de cada texto.
- [ ] **Step 3:** Si hay invenciones, ajustar el prompt (solo el prompt) y repetir. Puerta: 0 invenciones.

---

## Hito 7 y 8 — App y selector de modelo

### Task 23: App: ranking, ficha y recorte a resolución completa

**Files:**
- Create: `app.py`; Modify: `src/rarezas/tables.py` (lectura tolerante a esquema)
- Test: `tests/test_app.py`

**Interfaces:**
- Produces:
  - `def discover_runs(root: Path) -> list[str]`
  - `def marker_color(score: float) -> tuple[int,int,int]` y `def marker_radius(area: float) -> int`
  - `def detail_image(run: RunPaths, oid: int) -> tuple[Image.Image, bool]` — `(imagen, es_original)`; cae al PNG 96×96.
  - `def load_objects(run: RunPaths) -> pd.DataFrame` — `SchemaError("reejecuta el pipeline")` si falta una columna.

- [ ] **Step 1: Escribir el test que falla**

```python
def test_marker_scale_is_bounded():
    for s in (0.0, 0.5, 1.0):
        assert all(0 <= c <= 255 for c in marker_color(s))
    assert 1 <= marker_radius(1) <= 12

def test_detail_falls_back_when_original_missing(synthetic_run, tmp_path):
    root = Path(shutil.copytree(synthetic_run.root, tmp_path / "run"))
    run = load_run(root)
    moved = tmp_path / "gone.png"
    run.config.write_text(run.config.read_text().replace(str(synthetic_image), str(moved)))
    img, original = detail_image(run, 0)
    assert img.size == (96, 96) and original is False

def test_missing_column_gives_readable_error(synthetic_run, tmp_path):
    run = load_run(Path(shutil.copytree(synthetic_run.root, tmp_path / "run2")))
    df = read_parquet(run.objects).drop(columns=["s_morph"])
    write_parquet(df, run.objects)
    with pytest.raises(SchemaError, match="reejecuta"):
        load_objects(run)

def test_app_renders_ranking_and_detail(synthetic_run):
    at = AppTest.from_file("app.py", default_timeout=30)
    at.session_state["run_root"] = str(synthetic_run.root)
    at.run()
    assert not at.exception
    assert at.selectbox and at.button  # selector de ejecución y galería
```

- [ ] **Step 2: Verificar que falla** — FAIL.

- [ ] **Step 3: Implementar**

Barra lateral: ejecución (si `st.session_state["run_root"]` está, esa; si no, `discover_runs(<repo>/runs)`), proveedor, **modelo** (Task 24), umbral de rareza (`st.slider` 0–1, default 0), N de galería. Claves de widget fijas: `run`, `provider`, `model`, `threshold`, `gallery_n`, `query`. Vista: `preview.png` + marcas con `ImageDraw` (radio `2 + 10·sqrt(area/area.max())`, color por rampa azul→amarillo), galería en `st.columns(5)` con recortes y `st.button` por oid; ficha con `detail_image`, tabla de parámetros, 3 vecinos con distancia, flags en palabras y explicación con `st.caption("Generada automáticamente …")`. `st.cache_data` para `load_objects` y `detail_image`.

- [ ] **Step 4: Pasar y commitear** — PASS; `feat: Streamlit ranking and object detail`.

### Task 24: Búsqueda en lenguaje natural y selector de proveedor/modelo (hito 8)

**Files:**
- Modify: `app.py`, `src/rarezas/cli.py`
- Test: `tests/test_app_search.py`

**Interfaces:**
- Produces:
  - La app llama a `make_provider(cfg, provider_name, model)` (Task 16) envuelto en `st.cache_resource` con clave `(provider_name, model)`.
  - En `eval`: `--provider` y `--model` sobreescriben la config.

- [ ] **Step 1: Escribir el test que falla**

```python
def test_search_shows_interpretation_and_filter(synthetic_run, monkeypatch):
    monkeypatch.setattr("app.make_provider", lambda cfg, p=None, m=None: FakeProvider([GOOD_JSON]))
    at = AppTest.from_file("app.py", default_timeout=30)
    at.session_state["run_root"] = str(synthetic_run.root)
    at.run()
    at.text_input[0].set_value("las 5 más raras").run()
    assert "Interpretado como" in " ".join(m.value for m in at.markdown)
    assert not at.exception

def test_llm_down_is_a_message_not_a_traceback(synthetic_run, monkeypatch):
    monkeypatch.setattr("app.make_provider", lambda cfg, p=None, m=None: RaisingProvider())
    at = AppTest.from_file("app.py", default_timeout=30)
    at.session_state["run_root"] = str(synthetic_run.root); at.run()
    at.text_input[0].set_value("x").run()
    assert not at.exception
    assert any("no se pudo conectar" in e.value for e in at.error)

def test_model_choice_changes_provider(synthetic_run, monkeypatch):
    seen = []
    def fake(cfg, p=None, m=None):
        seen.append((p, m)); return FakeProvider([GOOD_JSON])
    monkeypatch.setattr("app.make_provider", fake)
    at = AppTest.from_file("app.py", default_timeout=30)
    at.session_state["run_root"] = str(synthetic_run.root); at.run()
    at.selectbox(key="provider").set_value("opencode").run()
    at.selectbox(key="model").set_value("github-copilot/claude-sonnet-5").run()
    at.text_input[0].set_value("x").run()
    assert seen[-1] == ("opencode", "github-copilot/claude-sonnet-5")
```

- [ ] **Step 2: Verificar que falla** — FAIL.

- [ ] **Step 3: Implementar**

Caja de búsqueda → `answer(...)`; muestra tabla, "Interpretado como: …" y el filtro en `st.expander`. `st.error` con el mensaje del `ProviderError`/`QueryError` (texto español ya viene del proveedor). Selector de modelo alimentado por `list_models` (Task 20) con `st.selectbox(..., key="model", accept_new_options=True)`; al cambiar proveedor o modelo, la caché de recurso cambia de clave y la siguiente consulta usa el nuevo. Cada llamada ya escribe en `results/` vía `record_call`, que es la prueba del hito 8.

- [ ] **Step 4: Pasar y commitear** — PASS. **Hito 7 y 8 cumplidos**; `feat: NL search and model selector`.

---

## Cierre

- [ ] **Verificación final**

```bash
uv run pytest -v                 # sin -m slow
uv run pytest -v -m slow         # integración y coste
uv run rarezas run --image tests/fixtures/generated/synthetic.png --run-id final
streamlit run app.py
```

Comprobar a mano: ranking sobre sintética → abrir ficha → consulta "las 20 más raras" → cambiar modelo → consulta otra vez. Anotar en `results/` los tiempos del M4 y la decisión del hito 4.
