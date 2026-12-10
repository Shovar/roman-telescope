# Roman telescope - findings

Prototipo local para detectar objetos y explorar estructuras galácticas en imágenes
astronómicas. Procesa una imagen por tiles y clasifica cada recorte con Zoobot. Incluye
una app Streamlit para explorar las clasificaciones y consultar el catálogo en lenguaje
natural con un LLM intercambiable (cualquier servidor compatible con OpenAI, por ejemplo
Ollama, o el CLI de OpenCode).

Es un prototipo personal, no un producto: no hay API ni multiusuario, y todo el estado vive
en ficheros dentro de `runs/`.

## Cómo funciona

El pipeline son nueve pasos, en este orden:

1. **ingest**: lee la imagen (PNG, TIFF o FITS) a su precisión nativa y genera tiles con
   solape.
2. **detect**: detecta fuentes con SEP sobre la luminancia, con una segunda pasada para
   objetos de bajo brillo superficial y descarte de artefactos de borde y zonas sin datos.
3. **dedupe / filter**: fusiona detecciones duplicadas y descarta estrellas, rayas de
   difracción y objetos en el borde; los saturados se marcan, no se borran.
4. **ids / group**: asigna identificadores estables y agrupa fragmentos del mismo objeto
   por contención.
5. **cutout / morph**: crea recortes y mide concentración, asimetría, suavidad, color y
   elipticidad.
6. **classify**: usa Zoobot Euclid preentrenado para estimar características
   morfológicas. El mismo encoder proporciona vectores para buscar objetos parecidos.

La app muestra el ranking, el detalle y el visor de cada objeto, exporta el resultado a
CSV y permite búsquedas en lenguaje natural que se traducen a filtros validados contra un
esquema. Si el modelo no responde o la pregunta no encaja, hay filtros manuales en la
barra lateral y un pequeño conjunto de reglas como respaldo.

Los pasos individuales se pueden repetir con `--steps` (por ejemplo
`--steps cutout,morph,classify`), lo que reutiliza los recortes de una ejecución anterior.

## Qué significan las clasificaciones

La vista ordena por la confianza de la respuesta principal o, al elegir una
característica, por su probabilidad conjunta. Las preguntas dependientes se multiplican
por las probabilidades de sus respuestas precursoras; no se deben comparar directamente
las probabilidades de preguntas distintas. Son estimaciones de fracciones de voto, no
certezas ni una validación para Roman. Zoobot solo clasifica lo que detecta el pipeline;
no recupera galaxias omitidas. El modelo no incluye una clase de anillos.

El checkpoint se descarga de Hugging Face en la primera ejecución y se comprueba su
SHA-256. Se usa RGB a 224×224 y valores entre 0 y 1; no se ha podido confirmar que
ese sea exactamente el preprocesado utilizado para entrenar este checkpoint. La ficha
del checkpoint no especifica licencia: compruébala antes de redistribuir los pesos.
Las ejecuciones antiguas se conservan sin cambios y requieren una ejecución nueva
para clasificarlas con Zoobot.

## Requisitos

- macOS o Linux con Python 3.11+
- [uv](https://docs.astral.sh/uv/)
- Para el LLM (opcional): un servidor compatible con OpenAI (por ejemplo Ollama en
  `http://localhost:11434/v1`) o el CLI de `opencode` en el `PATH`

`torch` y `zoobot` se instalan desde `uv sync`; la primera clasificación descarga el
checkpoint de Zoobot y tarda bastante más que las siguientes.

## Instalación

```bash
uv sync
```

## Uso

Procesar una imagen:

```bash
uv run rarezas run --image ruta/a/imagen.png --run-id mi-ejecucion
```

Opciones útiles de `run`:

- `--steps ingest,detect,...` repite solo esos pasos de una ejecución existente.
- `--crop x0,y0,w,h` procesa un recorte; el recorte se conserva al reutilizar el run.
- `--runs-dir ruta` escribe las ejecuciones fuera de `runs/`.
- `--config ruta.yaml` sobrescribe la configuración por defecto.

Generar una hoja de contactos del top 50:

```bash
uv run rarezas report --run mi-ejecucion --top 50
```

Evaluar el corpus de consultas en lenguaje natural contra un modelo:

```bash
uv run rarezas eval --run mi-ejecucion --dry-run   # cuenta las llamadas previstas
uv run rarezas eval --run mi-ejecucion --provider openai_compat --model llama3.2:3b
```

Con `--explanations` evalúa en su lugar las explicaciones de objetos. Los resultados se
escriben en `results/`.

Abrir la aplicación:

```bash
uv run streamlit run app.py
```

O usa el lanzador de macOS, que pide una imagen, la procesa y abre la app:

```bash
./scripts/probar-app.command
```

Para revisar y etiquetar a mano un tramo del ranking hay una hoja HTML autocontenida:

```bash
uv run python scripts/make_label_sheet.py --run runs/mi-ejecucion \
    --rank-from 51 --rank-to 300 --sample 150
```

Las etiquetas que se guardan desde la app van a `runs/<id>/labels.csv` y se pueden
comparar con el ranking mediante `python -m rarezas.regression --run runs/<id>`.

El proveedor y el modelo del LLM se eligen en la propia app. La configuración por defecto
está en `config/default.yaml`; el vocabulario y los presets de consulta viven en
`config/vocab.yaml` y `config/queries.yaml`.

## Contenido de una ejecución

Cada carpeta de `runs/` contiene:

```text
config.yaml         configuración efectiva, tamaño y sha256 de la imagen
tiles.parquet       rejilla de tiles
objects.parquet     catálogo de objetos y sus medidas
cutouts/            un PNG por objeto
morphology.parquet  probabilidades Zoobot
embeddings.npy      vectores del encoder, en el orden de morphology.parquet
preview.png         vista reducida para la app
run.log             una línea por paso, con tiempo y memoria
labels.csv          etiquetas de revisión (si las hay)
```

## Tests

```bash
uv run pytest
```

Los tests marcados como `slow` hacen integración real y se pueden omitir con
`uv run pytest -m "not slow"`.

## Estructura

```text
app.py               interfaz Streamlit
src/rarezas/         pipeline, detección, morfología, Zoobot, LLM y CLI
src/rarezas/llm/     proveedores, esquema de filtros, consultas y evaluación
config/              configuración, vocabulario y corpus de consultas
docs/reviews/        revisión manual del ranking y hojas de etiquetado
docs/superpowers/    diseño y plan de desarrollo
scripts/             lanzador y utilidades
tests/               tests unitarios y de integración
```

`data/`, `runs/`, `cache/` y `results/` no se versionan: contienen imágenes, ejecuciones y
resultados locales.

## Estado

Las revisiones históricas en `docs/` describen el sistema anterior de rareza y no
constituyen una evaluación de Zoobot. Para medir su precisión hacen falta etiquetas
independientes y representativas.
