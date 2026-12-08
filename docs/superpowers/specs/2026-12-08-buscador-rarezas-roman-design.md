# Diseño: buscador de rarezas en imágenes de Roman

Dec 8, 2026 · @toni

**Spec de origen:** `Spec buscador de rarezas en imágenes de Roman.md`
**Estado:** pendiente de aprobación

## 1. Intención

Responder con medidas, no con impresiones, si tres cosas funcionan sobre una imagen pública
de Roman: que el pipeline detecte lo que hay, que el ranking de rareza ponga arriba objetos
que merecen mirarse, y que un LLM pequeño traduzca consultas a filtros válidos y explique
fichas sin inventar. El resultado puede ser negativo y aun así ser útil.

Es un prototipo local, de un solo usuario, desechable. No se publica, no se despliega, no se
comparte.

## 2. Preguntas y qué significa "funciona"

| Pregunta | Medida | Umbral |
| --- | --- | --- |
| ¿El pipeline detecta lo que hay? | Imagen sintética con objetos inyectados | 8/8 detectados, 0 duplicados |
| ¿El ranking sirve? | Sintética: posición de los inyectados. Real: revisión manual del top 50 | ≥ 60 % de inyectados en el 5 % superior; ≥ 10 de 50 interesantes en Fornax A |
| ¿El LLM traduce bien? | 20 consultas con filtro esperado | ≥ 18 exactas; 0 campos fuera del esquema |
| ¿Las explicaciones son fiables? | 20 explicaciones revisadas a mano | 0 afirmaciones que no estén en la ficha |
| ¿Cabe en el M4? | Tiempo y pico de RSS del `run` completo con MPS | < 30 min y < 16 GB |
| ¿Importa el modelo? | **Cambiada** (ver §9.1): selector de modelo + registro de quién generó cada salida | Se puede cambiar proveedor/modelo sin reiniciar y queda registrado |

## 3. Alcance

**Dentro:** una imagen PNG/TIFF de `data/`, pipeline por tiles con artefactos en `runs/<id>/`,
ranking de rareza explicable, app Streamlit de un fichero, dos proveedores LLM, `rarezas eval`
sobre 20 consultas, tests de los cinco puntos del spec.

**Fuera:** FITS/ASDF, WCS como fuente de coordenadas, catálogos, multiépoca, API web, visor
piramidal, etiquetado humano, reajuste del ranking, publicación, licencias, CI, `claude_cli`,
`codex_cli`, `anthropic_api`, `copilot_cli` (ver §9.2), comparación automática de modelos.

**Anti-objetivos** (aunque el prototipo "funcione", sería un fallo):

- Que el LLM participe en la puntuación de rareza, o que un filtro no validado llegue a ejecutarse.
- Que el ranking premie picos de difracción, bordes de mosaico o píxeles saturados.
- Que una explicación afirme "es una lente" o cite cifras que no están en la ficha.
- Que el pipeline necesite la imagen entera en RAM.

## 4. Restricciones medidas del entorno

- MacBook Air M4, **24 GB** (el spec asumía 16: se mantiene 16 GB como objetivo, ya no como riesgo principal).
- Python de sistema 3.9.6 → **entorno 3.11 con `uv`**, el sistema no se toca.
- `ollama` con `llama3.2:3b` ya descargado. `opencode` con proveedores de GitHub Copilot conectados. `copilot` CLI presente pero no se usa.
- **No hay FITS público** de las primeras imágenes: la galería ofrece JPG (hasta 170 MB) y TIFF (1 GB), ya estirados y coloreados. Sin WCS.
- Fornax A está a 30 237 × 19 976; la versión de 12 000 × 7 928 (30 MB) permite un recorte de 4 000 × 4 000 a resolución plena. Esa es la entrada del hito 4.

## 5. Enfoques considerados

**A. Arquitectura del spec, módulos planos, score normalizado por rangos (elegida).**
Los cuatro pasos escriben Parquet/`.npy` y se pueden reejecutar por separado; el score es una
media ponderada de tres señales llevadas a [0,1] por rango. Elegida porque el spec ya fija los
artefactos, es la única que permite reejecutar desde un paso intermedio sin repetir embeddings,
y el rango hace que "top 5 %" tenga un significado estable y que los pesos sean comparables.

**B. Notebook-first.** Explorar umbrales en Jupyter y portar a CLI después. Más rápido para
calibrar el hito 4, pero duplica la lógica y la app necesita artefactos en disco igualmente.
Descartada: el calibrado se hace contra `objects.parquet`, que el notebook consumiría igual.

**C. DuckDB/SQLite como almacén de objetos.** Las consultas del LLM saldrían casi gratis.
Descartada: añade un motor y un esquema que el spec excluye explícitamente, y con ≤ 20 000
filas pandas + pyarrow filtran en milisegundos.

**Desviación menor de A:** el spec dibuja `ingest/ detect/ filter/ ...` como paquetes; cada uno
es un solo fichero, así que van como módulos planos (`detect.py`, `filtering.py`, …). Sin
subpaquetes de un fichero.

## 6. Arquitectura y contratos

### 6.1 Repo

```
roman-telescope/
  pyproject.toml            # uv, python 3.11, entrypoint `rarezas`
  config/default.yaml
  config/vocab.yaml
  config/queries.yaml       # 20 consultas con filtro esperado (eval)
  src/rarezas/
    config.py               # carga/valida YAML, RunContext (rutas, versiones, seed)
    ingest.py               # imagen -> tiles + preview
    detect.py               # sep por tile
    filtering.py            # dedupe global, estrellas, borde, saturación
    cutout.py               # recorte 96x96 asinh
    embed.py                # DINOv2 + caché sqlite
    morph.py                # C, A, S, elipticidad, color
    score.py                # LOF + IForest + morfología, vecinos
    pipeline.py             # orquestación de pasos
    cli.py                  # run | eval
    llm/
      base.py               # Protocolo LLMProvider + errores
      schema.py             # FILTER_SCHEMA + parse_filter/resolve_vocab/build_sql_plan
      prompts.py            # system prompts y few-shots (ES)
      query.py              # texto -> filtro validado -> DataFrame
      explain.py            # ficha -> texto + caché + chequeo numérico
      openai_compat.py
      opencode.py
      catalog.py            # list_models(provider) para el selector
  app.py
  tests/
    fixtures/make_synthetic.py
    test_*.py
  data/                     # imágenes descargadas (gitignored)
  runs/                     # artefactos (gitignored)
  results/                  # JSON de eval (gitignored)
  notebooks/
```

### 6.2 Artefactos de `runs/<run_id>/`

| Fichero | Contenido |
| --- | --- |
| `config.yaml` | config resuelta + versiones (python, torch, transformers, sep, sklearn), `image` (ruta, sha256, ancho, alto, crop), `seed`, `run_id`, `created_at` |
| `tiles.parquet` | `tile_id, x0, y0, w, h` en píxeles de la imagen completa |
| `objects.parquet` | ver 6.3 |
| `embeddings.npy` | `N × 384` float32, L2-normalizado, mismo orden de filas que `objects.parquet` |
| `cutouts/<oid>.png` | RGB 96×96 |
| `preview.png` | luminancia reducida a ≤ 1600 px de lado, para la app |
| `explanations.parquet` | `oid, text, provider, model, input_hash, created_at` |
| `run.log` | tiempos y contadores por paso |

Añadidos respecto al spec y por qué: `preview.png` porque la app no puede cargar la imagen
completa (§8); `run.log` para medir el criterio de tiempo/memoria; `neighbor_dist` y
`color_index` porque la ficha y los filtros los necesitan (§9.3).

### 6.3 Esquema de `objects.parquet`

Obligatorias del spec: `oid` int64, `x` `y` float64 (centro en la imagen completa), `area`
float64 (píxeles del objeto), `ellipticity` float32 (`1 - b/a` de los segundos momentos de SEP),
`C` `A` `S` float32, `score` `s_lof` `s_iso` `s_morph` float32, `neighbors` list<int64> (8 oid),
`flags` int32.

Añadidas: `x0,y0,size` int32 (caja del recorte), `fwhm` float32, `kron_radius` float32,
`saturation_frac` float32, `color_index` float32, `neighbor_dist` list<float32>, `tile_id` int32.

`flags` (bits): 1 = a menos de 16 px del borde de la **imagen** (no del tile); 2 = entre 1 % y 5 %
de píxeles saturados; 4 = fusionado desde varios tiles.

### 6.4 Pasos

**ingest** — Abre con PIL (sin cargar la imagen completa si el crop no la necesita: `Image.crop` sobre el fichero en streaming cuando sea posible). Si `--crop` está, corta antes de nada. Genera tiles de 512 con 64 de solape, recortando el último de cada eje al borde. Guarda manifiesto y `preview.png`. WCS: se intenta leer de los tags TIFF; si no hay, `wcs: null` y no se usa.

**detect** — Por tile: `sep.Background(lum)` (box 64, filter 3), resta, `sep.extract(thresh=1.5, err=globalrms, minarea=5)`. De SEP se guardan `x,y,npix,flux,a,b,theta,peak`. Coordenadas a la imagen completa. FWHM ≈ `2.3548·sqrt(a·b)`.

**filtering** — En este orden:
1. **Dedupe global**: agrupa detecciones de cualesquiera tiles a < 3 px (grid hash de 3 px, no O(n²)); conserva la de mayor `npix`; las fusionadas marcan bit 4. Se hace **antes** del filtro de borde, porque con 64 px de solape un objeto que cruza el borde de un tile aparece entero en el vecino y el dedupe ya lo resuelve.
2. **Estrellas**: `fwhm < 1.2 × psf_fwhm_del_tile` **y** `flux/peak < 1.3 · fwhm²` → fuera. `psf_fwhm_del_tile` = mediana de FWHM del tile (robusta a objetos extensos). Si el tile tiene < 20 objetos, se usa la mediana global. El segundo criterio es el proxy de concentración que se puede calcular con lo que devuelve SEP: para una gaussiana `flux/peak = 1.133·fwhm²`, así que un objeto con alas o con brillo extendido lo supera. **No** usa `C`, que todavía no existe en este punto del pipeline (§14.2).
3. **Borde de la imagen**: centro a < 8 px de cualquier borde de la imagen completa → fuera (no se puede recortar). Entre 8 y 16 px → se queda con bit 1.
4. **Saturación**: `saturation_frac > 5 %` → fuera; 1–5 % → bit 2. Saturado = canal máximo ≥ 250 en 8 bits.
5. **Cap**: si quedan > `max_objects` (20 000), se conservan los de mayor `flux` y se avisa en el log. Evita que un campo denso convierta el ranking en una muestra accidental.

`oid` se asigna al final, ordenando por `(y, x)` redondeados, para que dos ejecuciones con la misma entrada den los mismos ids.

**cutout** — `kron_radius` con `sep.kron_radius(..., r=6.0)`; lado = `max(64, 3·kron_radius)`; clamp a los bordes de la imagen con relleno de ceros. Normalización: percentiles 0.5–99.5 del recorte → [0,1], luego `asinh(v/0.1)/asinh(1/0.1)`, a PNG 8 bits.

**embed** — `facebook/dinov2-small` (384 dims), CLS token, L2-normalizado. Recorte 96×96 → 224×224 bicúbico, normalización ImageNet, `torch.no_grad`, lotes de 128, MPS si está. Caché global en `cache/embeddings.sqlite3` con clave `sha256(bytes del PNG) + nombre del modelo`; se puede borrar sin consecuencias.

**morph** — Paso independiente y reejecutable: abre la imagen original **una vez**, recorre
`objects.parquet` y, por objeto, trabaja sobre la caja `x0,y0,size` con margen de 8 px. El fondo
local se estima con `sep.Background` sobre esa caja y se resta; la máscara es `I > 1.5·rms_local`.
No lee `cutouts/*.png` (ya está estirado a 8 bits con asinh) ni depende de que el paso `cutout`
se haya ejecutado. Sobre esos píxeles float:
- `C = 5·log10(r80/r20)`, radios que contienen el 20 % y el 80 % del flujo ordenando píxeles por radio.
- `A`: suma |I − I_rotada180| / suma |I| dentro de la máscara.
- `S = (ΣI − Σ box3(I)) / ΣI`, `box3` con `scipy.ndimage.uniform_filter`.
- `color_index = (R̄ − B̄)/(R̄ + B̄ + 1e-6)` sobre la máscara; `rojo` si > 0.05, `azul` si < −0.05.

Se calculan también sobre la imagen real aunque el estiramiento no sea lineal: el spec ya avisa de que sirven para explicar, no para decidir (§12). `ellipticity` **no se recalcula** aquí: es la de los segundos momentos de SEP guardada en `detect`. `color_index` sale de los canales R y B originales, no del PNG estirado.

**score** — Tres señales crudas y su normalización:
1. `s_lof`: `LocalOutlierFactor(n_neighbors=20, metric="cosine")`, anomalía = `−score_samples`.
2. `s_iso`: PCA a 32 dims (`random_state=seed`) → `IsolationForest(n_estimators=200, random_state=seed)`, anomalía = `−score_samples`.
3. `s_morph`: para cada uno de `C, A, S, ellipticity`, `z = (x − mediana)/(1.4826·MAD)` con MAD con suelo `1e-6`; crudo = `max(|z|)`. Los dos mayores |z| por objeto se guardan para la ficha (recalculables desde las columnas).
4. Normalización por rango: `s = rango_medio/(n−1)` ascendente, de modo que cada señal queda uniforme en [0,1] y los pesos significan lo mismo.
5. `score = 0.4·s_lof + 0.4·s_iso + 0.2·s_morph`. Desempate por `oid`.
6. Vecinos: `NearestNeighbors(metric="cosine")` con `k=9`, se guardan 8 oid y sus distancias.

Todo determinista con la semilla de config; `numpy.random.seed`, `random.seed`, `torch.manual_seed`.

### 6.5 `config/default.yaml` (claves y valores iniciales)

`tile.size: 512`, `tile.overlap: 64`, `detect.threshold_sigma: 1.5`, `detect.minarea: 5`,
`detect.background_box: 64`, `detect.background_filter: 3`, `filter.dedupe_px: 3`,
`filter.border_px: 8`, `filter.flag_border_px: 16`, `filter.star_fwhm_ratio: 1.2`,
`filter.star_flux_peak_factor: 1.3`, `filter.saturation_value: 250`, `filter.saturation_drop: 0.05`,
`filter.saturation_flag: 0.01`, `filter.max_objects: 20000`, `cutout.min_side: 64`,
`cutout.kron_scale: 3.0`, `cutout.size: 96`, `cutout.asinh_a: 0.1`, `embed.model: facebook/dinov2-small`,
`embed.batch: 128`, `score.pca_dims: 32`, `score.lof_k: 20`, `score.iforest_estimators: 200`,
`score.weights: {lof: 0.4, iso: 0.4, morph: 0.2}`, `score.neighbors: 8`, `color.threshold: 0.05`,
`preview.max_side: 1600`, `seed: 42`, `llm.provider: openai_compat`, `llm.model: llama3.2:3b`,
`llm.base_url: http://localhost:11434/v1`, `llm.temperature: 0`, `llm.timeout_s: 120`,
`paths.data: data`, `paths.runs: runs`, `paths.cache: cache`, `paths.results: results`.

`config/vocab.yaml` (calibrable sin tocar prompts):

```yaml
alargada:       {ellipticity_min: 0.45}
muy_alargada:   {ellipticity_min: 0.60}
asimétrica:     {A_min: 0.60}
muy_asimétrica: {A_min: 0.80}
compacta:       {C_min: 1.60}
difusa:         {C_max: 1.00}
suave:          {S_max: 0.20}
```

## 7. LLM

### 7.1 Interfaz

```python
class LLMProvider(Protocol):
    name: str
    model: str
    def generate_structured(self, system: str, user: str, schema: dict) -> dict: ...
    def generate_text(self, system: str, user: str, max_words: int) -> str: ...
```

`openai_compat` usa `POST {base_url}/chat/completions` con `response_format={"type":"json_schema", ...}`;
si el servidor lo rechaza (400), reintenta con `json_object`, y si tampoco, con instrucciones en el prompt.
`opencode` ejecuta `opencode run -m <modelo> --format json "<prompt>"` con `cwd` en un directorio
temporal **vacío** y sin `--auto`, de modo que no haya nada que leer ni permiso para escribir;
el prompt pide solo JSON. En ambos casos la app extrae el primer objeto JSON balanceado (tolerando
cercas ``` y texto alrededor) y **valida siempre** contra el esquema.

Claves: solo por variable de entorno; `config.yaml` guarda el **nombre** de la variable. OpenCode
no ve credenciales.

### 7.2 Esquema de filtros y validación

`llm/schema.py` contiene el JSON Schema que se envía al modelo y el validador que se ejecuta
después. Campos: `order_by` ∈ {score, ellipticity, area}; `limit` ∈ [1,200]; `score_min` ∈ [0,1];
`ellipticity_min|max` ∈ [0,1]; `C_min|max`, `A_min|max`, `S_min|max` (rangos libres > 0);
`color` ∈ {rojo, azul}; `region` = `{"x":[0,1],"y":[0,1]}`; `similar_to` int > 0; `clarify` string.

Reglas duras, todas con test:
- Clave desconocida → `FilterError` que lista las permitidas. **Nunca** se pasa al ejecutor.
- `"vocab:palabra"` en un campo numérico → se resuelve con `vocab.yaml`; si la palabra o el campo
  no existen → `FilterError`.
- `min > max`, `limit` fuera de rango, `region` invertida o fuera de [0,1] → `FilterError`.
- `clarify` es exclusivo: si viene, no se ejecuta ninguna consulta y la app muestra la pregunta.
- La ejecución se construye con una lista blanca de columnas y operadores; el texto del modelo
  no se interpola nunca en una consulta.

Reintento: un fallo de validación se reenvía **una vez** con el error como contexto; si vuelve a
fallar, `QueryError` y mensaje al usuario. Temperatura 0.

"Interpretado como: …" se genera con plantilla desde el filtro resuelto (no con el LLM), así es
determinista y testable.

### 7.3 Prompts

System: rol (traducir español a un objeto JSON de filtros), esquema, tres ejemplos (uno simple,
uno con `vocab:`, uno con `similar_to`), regla de aclarar en vez de inventar, y "responde solo JSON".
Explicación: máximo 80 palabras, español, tres partes (qué lo distingue / a qué se parece / qué
comprobar), prohibido clasificar, obligatorio citar cifras de la ficha. Guarda anti-alucinación
automática: si el texto contiene un número que no aparece en el payload, se reintenta una vez.

### 7.4 Caché y registro

- Explicaciones: clave `sha256(payload canónico + provider + model)`; se guarda en `explanations.parquet` y se reutiliza al reabrir la ficha.
- Cada consulta y cada explicación registra proveedor, modelo, latencia y ok/fallo en `results/<fecha>-<provider>-<model>.jsonl`. Sin esto no hay forma de responder "¿importa el modelo?".

### 7.5 `rarezas eval`: canonización y corpus

**Canonización** (misma función que usa la app, para que no haya dos verdades):
1. Se resuelve `vocab:` a número antes de comparar.
2. Las claves se comparan como conjunto **exacto**: un campo de más o de menos es un fallo. El
   prompt exige emitir siempre `order_by` y `limit`, así que no hay "default implícito" ambiguo.
3. Flotantes con tolerancia `1e-6`; el resto, igualdad exacta.
4. Para los casos ambiguos, el esperado es `{"clarify": true}` y cualquier `clarify` no vacío cuenta
   como acierto: la forma exacta de la pregunta no se puntúa.
5. Si el modelo devuelve `clarify` cuando se esperaba un filtro (o al revés), es fallo.

**Corpus de 20 consultas** (`config/queries.yaml`, escritas en el plan, no por el modelo): 2 de
orden y límite; 3 de `score_min` + límite; 2 de rango de elipticidad; 2 con varios filtros
métricos; 2 con una palabra de vocabulario; 2 con dos palabras; 2 con `region` + morfología; 2
con `similar_to`; 1 de color; 2 ambiguas que deben pedir aclaración. Las de `similar_to` usan el
marcador `{{top_oid}}`, que `eval` sustituye por el objeto de mayor `score` de la ejecución, para
que el corpus no quede atado a un `run_id`.

**Umbral:** las 18/20 se miden sobre el **modelo por defecto de la configuración**
(`llama3.2:3b`). Cualquier otro modelo que se pruebe se reporta aparte, sin sustituir la marca.
La revisión de las 20 explicaciones usa los 20 objetos de mayor `score` de la ejecución de Fornax A.

## 8. App (`app.py`)

Barra lateral: ejecución (`runs/*`), proveedor (solo `openai_compat`, `opencode`), **modelo**
(`st.selectbox` con `list_models(provider)` cacheado, editable), umbral de rareza, N de la galería,
y aviso visible de "generada automáticamente".

Vista principal: `preview.png` con marcas dibujadas con PIL (color = score, radio = área) y galería
de recortes ordenados por score. Selección: recorte a resolución completa leyendo la imagen
original (cae al PNG 96×96 si el original ya no está), parámetros, 8 vecinos con distancia,
`flags` en palabras y explicación.

Búsqueda: `st.text_input` → proveedor → `query.run(text)` → tabla filtrada + línea
"Interpretado como: …" + JSON del filtro en un `st.expander`.

La imagen completa nunca se sirve al navegador: solo `preview.png` y recortes.

## 9. Enmiendas al spec

1. **Hito 8 — comparación de modelos → selector + registro.** Tu decisión: no hay tabla comparativa; la app permite elegir proveedor y modelo y cada salida queda etiquetada con quién la generó. Se conserva la pregunta "¿importa el modelo?" como exploración manual opcional.
2. **Proveedores: 2, no 4.** Se implementan `openai_compat` (Ollama y cualquier endpoint compatible) y `opencode` (tu suscripción Copilot, con selección de modelo dentro de la suscripción). `anthropic_api` y `copilot_cli` quedan fuera del prototipo; la interfaz `LLMProvider` los admite después sin tocar la app.
3. **`neighbor_dist`**: la explicación debe citar "los tres vecinos más cercanos con su distancia" y el esquema del spec solo guarda `neighbors` (oid). Se añade la columna paralela de distancias.
4. **`region` en fracciones [0,1]**, no en píxeles. El spec se contradice (tabla "píxeles", ejemplo `{"x":[0,0.5]}`) y el modelo no puede conocer el tamaño de la imagen. La app la convierte a píxeles al ejecutar.
5. **`similar_to` recalcula similitud** sobre `embeddings.npy` en vez de devolver solo los 8 vecinos guardados, porque el ejemplo del spec pide `limit: 20`.
6. **Recorte 96×96 → 224×224 antes de DINOv2.** El modelo exige múltiplos de 14; 96 no lo es. El PNG guardado sigue siendo 96×96 para galería y caché.
7. **Interpretado como…** se genera con plantilla, no con el LLM: menos latencia, cero alucinación en esa línea.
8. **`scipy` añadido** al stack para el perfil de Sérsic de la imagen sintética y el filtro `box3`.
9. **`preview.png`** como artefacto, porque la app no puede cargar la imagen completa.
10. **Tope de objetos (`max_objects: 20000`)** por ejecución, con descarte determinista por flujo y aviso en el log. Sin tope, un campo denso hace que el ranking dependa de una muestra accidental y dispara el tiempo.
11. **Módulos planos** en vez de un directorio por paso (cada paso es un fichero).

## 10. Decisiones tomadas por mí (revísalas mientras lees)

- Proyecto en la raíz de `roman-telescope/`, no en un subdirectorio `roman-rarezas/`; `git init` y `.gitignore` con `data/ runs/ cache/ results/ .venv/`.
- Entrada del hito 4: JPG de 12 000 × 7 928 de Fornax A (`roman.ipac.caltech.edu/image/roman20261207e`, descarga de 30,2 MB), guardado como `data/fornax_a_12000.jpg`, recorte centrado de 4 000 × 4 000 (centro del encuadre, donde está la galaxia).
  Motivo: suficiente resolución para que un objeto de ~20 px no sea un bloque, y campo con galaxias
  distintas entre sí; el recorte completo de 30 237 px no aporta nada al criterio y multiplica el tiempo.
- Imagen sintética de 3 000 × 3 000 **RGB**, con ~400 objetos de fondo + 8 inyectados (anillo, par
  fusionándose, arco, cola), generada por script determinista, no un PNG versionado. Los inyectados
  son **deliberadamente marginales**: contraste 4–8σ, dos cruzan un borde de tile, uno es compacto
  pero con alas (para que no lo coma el filtro de estrellas) y todos llevan tinte rojo o azul para
  poder probar el filtro de color.
- Si una explicación sigue sin pasar el chequeo numérico tras el reintento, **no se muestra**: la app
  dice que no se pudo generar una explicación fiable y ofrece reintentar. Mejor ningún texto que uno
  inventado, y así la revisión de las 20 no discute matices.
- `vocab:` se resuelve sin acentos, sin mayúsculas y con espacios → `_` (`vocab:asimétrica` == `vocab:asimetrica`).
- Normalización del score por rango (no min-max ni z-score): robusta a outliers y hace que "top 5 %" sea exacto.
- Dedupe antes del filtro de borde; los bits de `flags` son diagnósticos, no motivos de descarte.
- UI y textos en español; identificadores y docstrings en inglés.
- `uv` para el entorno; sin Docker, sin conda.

## 11. Lo que queda al implementador

- Redacción exacta de los prompts y de los tres few-shots (el plan fija el contenido, no las palabras).
- Forma de dibujar las marcas sobre `preview.png` (PIL directo; sin matplotlib).
- Cómo se parte `pipeline.py` internamente y si `run.log` es logging estándar o JSON.
- Umbrales de vocabulario y de estrellas: valores iniciales arriba; se calibran con el hito 4 y se
  anotan en `config/default.yaml`, no en el prompt.
- Layout fino de la app dentro de las piezas descritas.

## 12. Riesgos concretos y su mitigación en este diseño

| Riesgo | Mitigación concreta |
| --- | --- |
| El ranking premia estrellas y picos de difracción | Filtro de estrellas por FWHM y flux/peak, bits de borde y saturación, revisión manual del top 50 con las marcas de la app |
| DINOv2 no separa morfologías astronómicas | El score combina 0,2 de morfología clásica; si el hito 4 falla, se prueba CLIP o un autoencoder sin cambiar artefactos |
| La imagen es un JPG estirado y coloreado | Morfología solo explica (20 %), nunca decide; `color_index` se documenta como estético |
| El LLM devuelve JSON válido pero filtros absurdos | Esquema + lista blanca + comparación contra 20 filtros esperados en `rarezas eval` |
| `opencode run` mete texto o código alrededor del JSON | Extracción del objeto balanceado + validación + un reintento; caché de explicaciones |
| 16 GB / memoria | Embeddings con la imagen por tiles, lotes de 128, LLM solo tras cerrar el paso de embeddings |
| Un campo denso dispara el número de objetos | `max_objects` determinista por flujo + aviso |
| El recorte de 4 000² no tiene 10 objetos interesantes | Es un resultado válido del prototipo; antes de bajar el listón se revisan filtrado y normalización del recorte, como dice el spec |

## 13. Hitos revisados

| # | Hito | Criterio de aceptación verificable |
| --- | --- | --- |
| 1 | Esqueleto, CLI e imagen sintética | `uv run rarezas run --image tests/fixtures/synthetic.png` escribe `objects.parquet` con las columnas obligatorias |
| 2 | Teselado, detección y filtrado | 8/8 inyectados detectados, 0 duplicados en el solape, 0 objetos a < 8 px del borde |
| 3 | Embeddings y score | ≥ 6 de 8 inyectados en el 5 % superior; tiempo y RSS anotados |
| 4 | Imagen real de Roman (Fornax A) | Top 50 revisado a mano: ≥ 10 interesantes. **Puerta de decisión** |
| 5 | LLM: consultas | ≥ 18/20 filtros exactos con el modelo por defecto (`llama3.2:3b`); 0 campos fuera del esquema |
| 6 | LLM: explicaciones | 20 revisadas (top 20 de Fornax A); 0 datos inventados; 0 explicaciones mostradas sin superar el chequeo numérico |
| 7 | App Streamlit | Se navega el ranking, se abre una ficha y se busca en lenguaje natural |
| 8 | Selector de modelo | Cambiar proveedor/modelo en la barra lateral surte efecto sin reiniciar y queda registrado en `results/` |

## 14. Revisión del builder: los ocho huecos, resueltos

Un revisor independiente leyó el diseño como si tuviera que planificarlo sin acceso a nosotros.
Estas son las decisiones que faltaban; todas quedan cerradas aquí y ninguna requiere tu respuesta.

| # | Hueco | Resolución |
| --- | --- | --- |
| 1 | Qué píxeles consume `morph` | Imagen original, caja con 8 px de margen, fondo local con SEP, máscara `I > 1.5·rms`, píxeles float. No lee los PNG estirados ni exige que `cutout` haya corrido. |
| 2 | Con qué `C` filtra estrellas | No con `C` (aún no existe): FWHM relativa a la PSF del tile **y** `flux/peak < 1.3·fwhm²`. |
| 3 | Semántica exacta de `eval` | Vocabulario resuelto, conjunto de claves exacto, flotantes con tolerancia, `clarify` puntuado por presencia. 18/20 sobre el modelo por defecto. |
| 4 | Quién escribe las 20 consultas y qué mezcla | Yo, en `config/queries.yaml`, con la mezcla de §7.5; `similar_to` usa `{{top_oid}}`. Las 20 explicaciones son el top 20 de Fornax A. |
| 5 | Archivo y recorte del hito 4 | JPG de 12 000 × 7 928 desde la página de Fornax A, recorte centrado de 4 000². |
| 6 | Dificultad de la sintética | Inyectados marginales (4–8σ), dos cruzando tiles, uno compacto con alas, tinte de color; imagen RGB. |
| 7 | Explicación que no pasa el chequeo tras el reintento | No se muestra; mensaje y botón de reintento. |
| 8 | Acentos y mayúsculas en `vocab:` | Se pliegan; `vocab:asimétrica` == `vocab:asimetrica`. |
