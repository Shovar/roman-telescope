# Roman Telescope - Findings

<video src="https://cdn.jsdelivr.net/gh/Shovar/roman-telescope@main/docs/media/RomanTelescope.mp4" controls muted loop playsinline width="100%"></video>

[See full size video](https://cdn.jsdelivr.net/gh/Shovar/roman-telescope@main/docs/media/RomanTelescope.mp4)

Local prototype for detecting objects and exploring galactic structures in astronomical images. Processes an image by tiles and classifies each cutout with Zoobot. Includes a Streamlit app to browse classifications and query the catalog in natural language with a swappable LLM (any OpenAI-compatible server, e.g., Ollama, or the OpenCode CLI).

This is a personal prototype, not a product: no API, no multi-user support, and all state lives in files inside `runs/`.

## How It Works

The pipeline consists of nine sequential steps:

1. **ingest** — reads the image (PNG, TIFF, or FITS) at native precision and generates overlapping tiles.
2. **detect** — detects sources with SEP on luminance, with a second pass for low-surface-brightness objects and rejection of edge artifacts and no-data zones.
3. **dedupe / filter** — merges duplicate detections and discards stars, diffraction spikes, and edge objects; saturated objects are flagged, not removed.
4. **ids / group** — assigns stable identifiers and groups fragments of the same object by containment.
5. **cutout / morph** — creates cutouts and measures concentration, asymmetry, smoothness, color, and ellipticity.
6. **classify** — uses the pre-trained Zoobot Euclid model to estimate morphological features. The same encoder provides vectors for finding similar objects.

The app displays rankings, object details, and a viewer for each object, exports results to CSV, and enables natural-language searches that translate to validated filters against a schema. If the model fails or the query doesn't fit, manual filters in the sidebar and a small fallback rule set are available.

Individual steps can be re-run with `--steps` (e.g., `--steps cutout,morph,classify`), reusing cutouts from a previous run.

## What the Classifications Mean

The view sorts by the confidence of the top answer or, when selecting a feature, by its joint probability. Dependent questions multiply by their precursor response probabilities; probabilities across different questions should not be compared directly. They are vote-fraction estimates, not certainties or a validation for Roman. Zoobot only classifies what the pipeline detects; it does not recover missed galaxies. The model does not include a ring class.

The checkpoint downloads from Hugging Face on first run and is verified via SHA-256. RGB at 224×224 with values in [0, 1] is used; it has not been confirmed this exactly matches the training preprocessing. The checkpoint does not specify a license—verify before redistributing weights. Old runs are preserved unchanged and require a fresh run to classify with Zoobot.

## Architecture

```
app.py               Streamlit interface
src/rarezas/         pipeline, detection, morphology, Zoobot, LLM, and CLI
src/rarezas/llm/     providers, filter schema, queries, and evaluation
config/              configuration, vocabulary, and query corpus
docs/reviews/        manual ranking reviews and labeling sheets
docs/superpowers/    design and development plan
scripts/             launchers and utilities
tests/               unit and integration tests
```

`data/`, `runs/`, `cache/`, and `results/` are not versioned: they contain local images, runs, and results.

## Run Contents

Each folder in `runs/` contains:

```
config.yaml          effective config, image size and sha256
tiles.parquet        tile grid
objects.parquet      object catalog and measurements
cutouts/             one PNG per object
morphology.parquet   Zoobot probabilities
embeddings.npy       encoder vectors, in morphology.parquet order
preview.png          reduced preview for the app
run.log              one line per step, with time and memory
labels.csv           review labels (if any)
```

## Status

Historical reviews in `docs/` describe the previous rarity system and do not constitute a Zoobot evaluation. Measuring its accuracy requires independent, representative labels.