# Roman telescope - findings

Prototipo local para buscar objetos  en imágenes públicas del telescopio espacial  
Roman. Procesa una imagen por tiles, detecta fuentes, calcula un embedding de cada recorte  
y ordena los objetos. Incluye una app Streamlit para explorar el ranking y  
consultar el catálogo en lenguaje natural con un LLM intercambiable (Ollama, Copilot u  
OpenCode).

Es un prototipo personal, no un producto: no hay API ni multiusuario, y todo el estado vive
en ficheros dentro de `runs/`.

## Cómo funciona

1. **ingest**: lee la imagen (PNG/TIFF) y genera tiles con solape.
2. **detect / filter / group**: detecta fuentes por luminancia, descarta duplicados, bordes y
 estrellas saturadas, y agrupa fragmentos del mismo objeto.
3. **embed / score**: calcula embeddings con DINOv2 y puntúa la rareza combinando LOF,
 Isolation Forest y rasgos morfológicos.
4. **app**: muestra el ranking, el detalle de cada objeto y permite búsquedas en lenguaje
 natural que se traducen a filtros validados contra un esquema.

Cada paso escribe Parquet y `.npy` en el directorio de la ejecución, así que se puede
reanudar desde cualquier punto.

## Requisitos

- macOS o Linux con Python 3.11+
- [uv](https://docs.astral.sh/uv/)
- Para el LLM: un servidor compatible con OpenAI (por ejemplo Ollama en
`http://localhost:11434/v1`) o el CLI de OpenCode

## Instalación

```bash
uv sync
```

## Uso

Procesar una imagen:

```bash
uv run rarezas run --image ruta/a/imagen.png --run-id mi-ejecucion
```

Generar una hoja de contactos del top 50:

```bash
uv run rarezas report --run mi-ejecucion --top 50
```

Abrir la aplicación:

```bash
uv run streamlit run app.py
```

O usa el lanzador de macOS, que pide una imagen, la procesa y abre la app:

```bash
./scripts/probar-app.command
```

La configuración por defecto está en `config/default.yaml`; se puede sobrescribir con
`--config`. El proveedor y el modelo del LLM se eligen en la propia app.

## Tests

```bash
uv run pytest
```

Los tests marcados como `slow` hacen integración real y se pueden omitir con
`uv run pytest -m "not slow"`.

## Estructura

```text
app.py               interfaz Streamlit
src/rarezas/         pipeline, detección, scoring, LLM y CLI
config/              configuración, vocabulario y corpus de consultas
docs/                diseño, plan y revisión manual del ranking
scripts/             lanzador y utilidades
tests/               tests unitarios y de integración
```

`data/`, `runs/`, `cache/` y `results/` no se versionan: contienen imágenes, ejecuciones y
resultados locales.

## Estado

Las cifras y conclusiones del prototipo están en `docs/superpowers/specs/` y
`docs/reviews/`. El resultado puede ser negativo y aun así ser útil: el objetivo es medir si
el ranking y el LLM sirven, no demostrar que funcionan.