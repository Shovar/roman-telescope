# Roman telescope - findings

Prototipo local para detectar objetos y explorar estructuras galácticas en imágenes
astronómicas. Procesa una imagen por tiles y clasifica cada recorte con Zoobot. Incluye
una app Streamlit para explorar las clasificaciones y
consultar el catálogo en lenguaje natural con un LLM intercambiable (Ollama, Copilot u  
OpenCode).

Es un prototipo personal, no un producto: no hay API ni multiusuario, y todo el estado vive
en ficheros dentro de `runs/`.

## Cómo funciona

1. **ingest**: lee la imagen (PNG/TIFF) y genera tiles con solape.
2. **detect / filter / group**: detecta fuentes por luminancia, filtra detecciones y
 agrupa fragmentos del mismo objeto.
3. **cutout / morph / classify**: crea recortes, mide su forma y usa Zoobot Euclid
 preentrenado para estimar características morfológicas. El encoder también proporciona
 vectores para buscar objetos parecidos.
4. **app**: muestra el ranking, el detalle de cada objeto y permite búsquedas en lenguaje
 natural que se traducen a filtros validados contra un esquema.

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
src/rarezas/         pipeline, detección, clasificación, LLM y CLI
config/              configuración, vocabulario y corpus de consultas
docs/                diseño, plan y revisión manual del ranking
scripts/             lanzador y utilidades
tests/               tests unitarios y de integración
```

`data/`, `runs/`, `cache/` y `results/` no se versionan: contienen imágenes, ejecuciones y
resultados locales.

## Estado

Las revisiones históricas en `docs/` describen el sistema anterior de rareza y no
constituyen una evaluación de Zoobot. Para medir su precisión hacen falta etiquetas
independientes y representativas.