# Spec: prototipo de detector de rarezas con LLM (Roman)

Dec 8, 2026 · @toni

## Objetivo y alcance

Prototipo personal, local y desechable para responder dos preguntas con una imagen real de Roman: si el ranking de rareza pone arriba objetos interesantes, y si un LLM traduce consultas a filtros y explica objetos de forma útil y fiable. No es un producto: sin publicación, sin API y sin multiusuario.

**Dentro del prototipo**

- Una imagen PNG o TIFF procesada por tiles: detección de fuentes, embeddings y puntuación de rareza.
- Una interfaz mínima para ver el ranking, abrir un objeto y buscar en lenguaje natural.
- Consultas en lenguaje natural y explicación por objeto con un LLM intercambiable (local o por API).
- Un registro de resultados para comparar modelos y ajustes.

**Fuera del prototipo**

- Repo público, licencias, CI y documentación para terceros.
- API web, visor con pirámide de tiles, etiquetado y reajuste del ranking.
- FITS y ASDF, coordenadas celestes, cruce con catálogos y análisis multiépoca.
- Proveedores CLI (`claude -p`, `codex exec`).

## Preguntas y criterios del prototipo

El prototipo se da por útil si cada pregunta tiene una respuesta medida, aunque sea negativa.

| Pregunta | Cómo se mide | Resultado esperado |
| --- | --- | --- |
| ¿El pipeline detecta lo que hay? | Imagen sintética con objetos inyectados | Todos detectados, sin duplicados en el solape |
| ¿El ranking sirve? | Sintética: posición de los inyectados. Real: revisión manual de los 50 primeros | Inyectados en el 5 % superior; al menos 10 de 50 interesantes |
| ¿El LLM traduce bien las consultas? | 20 consultas con filtro esperado | Al menos 18 exactas; ninguna ejecuta un campo fuera del esquema |
| ¿Las explicaciones son fiables? | Revisión manual de 20 explicaciones | Ninguna afirma datos que no estén en la ficha |
| ¿Importa el modelo? | Las mismas 20 consultas y 20 explicaciones con llama3.2:3b local y con un modelo servido por Copilot u OpenCode | Tabla comparativa de aciertos y latencia |
| ¿Cabe en el MacBook Air M4? | Tiempo y memoria del procesado completo con MPS | Menos de 30 minutos y por debajo de 16 GB |

## Arquitectura

Cuatro pasos de procesado escriben en el directorio de la ejecución; una app Streamlit de un solo fichero lee esos ficheros y llama al LLM configurado. No hay servidor ni base de datos.

&#91;embedded content: arquitectura · 4 pasos, app y LLM\]

El LLM puede ser local (Ollama) o un servicio en la nube (Copilot, OpenCode o una API); la app solo conoce la interfaz `LLMProvider`.

- El procesado (CLI) y la app son procesos independientes que comparten solo el directorio `runs/`.
- Los objetos y los embeddings van en Parquet y `.npy`; no hace falta base de datos.
- Streamlit se elige por rapidez de desarrollo; se puede sustituir por un notebook sin cambiar el resto.

## Entrada

Una imagen PNG o TIFF de las primeras imágenes públicas de Roman, descargada a mano en `data/`. Sin coordenadas celestes: todo en píxeles.

- La detección de fuentes se hace sobre la luminancia; el embedding, sobre el recorte RGB.
- El original no se modifica; todo lo derivado va a `runs/<id>/`.
- Pendiente de comprobar: qué ficheros de las primeras imágenes se pueden descargar (solo PNG y TIFF, o también FITS). FITS y ASDF quedan fuera del prototipo.

## Pipeline

Cada módulo lee y escribe en disco (Parquet y .npy), de modo que se puede reejecutar desde cualquier paso sin repetir los anteriores.

1. **ingest**: lee la imagen, extrae el WCS si existe y genera tiles de 512×512 px con 64 px de solape. Guarda un manifiesto con la posición de cada tile.
2. **detect**: sobre cada tile, estima y resta el fondo (`SEP`), detecta fuentes con umbral de 1,5σ y mínimo de 5 píxeles conectados, y deduplica objetos del solape por distancia (< 3 px).
3. **filter**: descarta estrellas puntuales (FWHM cercana a la PSF y alta concentración), objetos a menos de 8 px del borde del tile sin su continuación en el vecino, y objetos con más del 5 % de píxeles saturados.
4. **cutout**: recorta cada objeto en un cuadrado de lado `max(64, 3 × radio_Kron)` y lo reescala a 96×96 con normalización asinh.
5. **embed**: pasa cada recorte por DINOv2 (variante pequeña) sin ajuste y guarda el vector de 384 dimensiones; procesa en lotes de 128 y cachea por hash del recorte.
6. **morph**: calcula parámetros clásicos por objeto (elipticidad, concentración C, asimetría A, suavidad S, color si hay RGB) para explicar el ranking.
7. **score**: combina las señales de rareza (ver siguiente sección) y escribe la tabla final de objetos.

## Puntuación de rareza

La puntuación final es una media ponderada de tres señales normalizadas a rango \[0, 1\], de modo que ningún método por sí solo decide el ranking.

| Señal | Método | Peso inicial |
| --- | --- | --- |
| Distancia local | Local Outlier Factor sobre los embeddings (k = 20) | 0,4 |
| Aislamiento | Isolation Forest sobre el embedding reducido con PCA a 32 dimensiones | 0,4 |
| Morfología | Desviación robusta (MAD) de C, A, S y elipticidad respecto a la población | 0,2 |

**Explicabilidad.** Cada objeto guarda sus 8 vecinos más cercanos en el espacio de embeddings y los 2 parámetros morfológicos que más se desvían de la mediana (con su z robusta). La ficha muestra ambos para responder "por qué es raro".

**Validación.** Con una imagen que contenga objetos conocidos (lentes, fusiones, galaxias anillo), el criterio de aceptación es que al menos el 60 % de ellos queden en el 5 % superior del ranking.

## LLM: consultas y explicaciones

Un LLM traduce las frases del usuario a filtros validados y redacta la explicación de cada objeto; nunca interviene en la puntuación de rareza.

**Consultas en lenguaje natural**

Flujo: texto del usuario, LLM con salida JSON restringida a un esquema, validación en la app, consulta sobre `objects.parquet` y resultado con una línea "Interpretado como: ...".

| Campo del filtro | Significado |
| --- | --- |
| `order_by`, `limit` | Orden (`score`, `ellipticity`, `area`) y número de resultados |
| `score_min` | Puntuación mínima de rareza |
| `ellipticity_min`, `ellipticity_max` | Rango de elipticidad |
| `C`, `A`, `S` (`_min`, `_max`) | Rangos de concentración, asimetría y suavidad |
| `color` | `rojo` o `azul`, según el cociente de canales |
| `region` | Rectángulo en píxeles |
| `similar_to` | `oid` de un objeto: devuelve sus vecinos más cercanos |

El vocabulario cualitativo ("alargada", "muy asimétrica", "compacta") se traduce a umbrales definidos en `config/vocab.yaml`, no en el modelo, para calibrarlos sin tocar el prompt.

```json
// "las 20 más raras"
{"order_by": "score", "limit": 20}

// "objetos alargados y asimétricos en la mitad izquierda"
{"ellipticity_min": "vocab:alargada", "A_min": "vocab:asimetrica", "region": {"x": [0, 0.5]}}

// "parecidos al objeto 4812"
{"similar_to": 4812, "limit": 20}
```

Reglas de seguridad:

- La app rechaza cualquier campo o valor fuera del esquema; nunca ejecuta texto generado por el modelo.
- Si la consulta es ambigua o pide algo que no existe en los datos, el modelo devuelve una pregunta de aclaración en lugar de inventar un filtro.
- Un fallo de validación se reintenta una vez con el error como contexto; si falla otra vez, se informa al usuario.
- Temperatura 0; se registran consulta, filtro, proveedor, modelo y latencia en `results/`.

**Explicación por objeto**

Al abrir una ficha, el LLM recibe solo datos estructurados: la puntuación y sus tres componentes, los dos parámetros morfológicos que más se desvían (con su z robusta), los tres vecinos más cercanos con su distancia y los `flags` de calidad. No recibe la imagen.

- Produce como máximo 80 palabras en español con tres partes: qué lo distingue, con qué se parece y qué conviene comprobar (por ejemplo, si podría ser un artefacto).
- No clasifica: usa "podría" y cita las cifras de la ficha; nunca afirma que algo es una lente o una fusión.
- Se genera al abrir la ficha y se guarda en `explanations.parquet` (`oid`, texto, modelo, hash de la entrada).
- Se muestra con la marca "generada automáticamente".

**Modelo intercambiable**

La app solo habla con una interfaz `LLMProvider`; proveedor y modelo se eligen en `config/default.yaml` o en la barra lateral de la app.

| Proveedor | Qué cubre | Autenticación |
| --- | --- | --- |
| `openai_compat` | Ollama, LM Studio, llama.cpp, vLLM, la API de OpenAI o cualquier servidor compatible, incluido un equipo remoto con GPU | `base_url` y, si hace falta, clave en una variable de entorno |
| `anthropic_api` | Modelos de Claude por API | Clave de Claude Console en una variable de entorno; se factura por uso |
| `opencode` | `opencode run` o `opencode serve`, con los proveedores que el usuario haya conectado en OpenCode, incluida su suscripción de Copilot | Sesión del usuario en OpenCode; la app no ve credenciales |
| `copilot_cli` | `copilot -p ... -s` con el modelo elegido | Login previo de Copilot CLI o `COPILOT_GITHUB_TOKEN` en el entorno |

- Por defecto, un modelo local: Ollama con `llama3.2:3b` (alrededor de 2 GB), sin cuentas ni claves.
- La interfaz tiene dos métodos: `generate_structured(system, user, schema)`, que devuelve un objeto JSON, y `generate_text(system, user, max_words)`.
- Para la salida estructurada, cada proveedor usa su mecanismo nativo cuando existe (esquema JSON en `openai_compat` si el servidor lo admite, herramienta forzada en `anthropic_api`) y, si no, instrucciones en el prompt. La app valida siempre el resultado contra el esquema.
- Un proveedor en la nube recibe solo texto (consulta, esquema y datos de la ficha), nunca imágenes; la app muestra qué proveedor y modelo están activos.
- Las claves se leen de variables de entorno; la configuración guarda solo su nombre.
- Con un modelo local, el procesado de embeddings termina antes de cargar el LLM, para no superar los 16 GB.
- `claude_cli` y `codex_cli` quedan fuera del prototipo: se usan Copilot y OpenCode.

**Proveedores de suscripción: OpenCode y Copilot CLI**

- Son agentes de programación, no endpoints de modelo: se ejecutan en un directorio temporal vacío, sin permitir ninguna herramienta (ni shell ni escritura), y el prompt exige devolver solo JSON.
- La salida puede incluir texto adicional o bloques de código: la app extrae el JSON, lo valida contra el esquema y reintenta una vez.
- Cada llamada arranca un proceso, con latencia de segundos; con OpenCode se reduce el arranque usando `opencode serve`. Las explicaciones se cachean.
- Consumen la cuota de la suscripción: `rarezas eval` indica cuántas llamadas va a hacer antes de lanzarlas.
- Uso personal en la propia máquina. Si el prototipo se publicara algún día, habría que revisar las condiciones de GitHub y de OpenCode.

**Línea base local: llama3.2:3b**

- Se instala con `ollama pull llama3.2:3b`; ocupa poca memoria y deja margen de sobra para los embeddings.
- Se usa la salida estructurada de Ollama (parámetro `format` con el esquema JSON) y tres ejemplos de consulta en el prompt.
- Se espera que falle más que los modelos de suscripción en consultas con varios filtros; su papel es fijar la línea base de lo que puede hacer un modelo pequeño y local.

## Interfaz de la app

Una app Streamlit de un solo fichero (`app.py`) lee `runs/<id>/` y llama al proveedor de LLM configurado.

- Vista principal: la imagen reducida con marcas coloreadas por puntuación y una galería con los recortes del ranking.
- Al elegir un objeto: recorte a resolución completa, parámetros, ocho vecinos y explicación.
- Caja de búsqueda en lenguaje natural, con la línea "Interpretado como: ..." y el filtro JSON visibles.
- Barra lateral: ejecución, proveedor, modelo y umbral de rareza.
- La imagen completa nunca se carga en el navegador; se muestra una versión reducida.

## Datos de la ejecución

Todo lo derivado vive en el directorio de cada ejecución; el original no se toca.

```
runs/<run_id>/
  config.yaml          # parámetros y versiones (modelo, librerías, semilla)
  tiles.parquet        # manifiesto de tiles
  objects.parquet      # una fila por objeto
  embeddings.npy       # N × 384, mismo orden que objects.parquet
  cutouts/             # PNG 96×96 por objeto
  explanations.parquet # explicaciones generadas
```

| Columna de `objects.parquet` | Tipo | Descripción |
| --- | --- | --- |
| `oid` | int | Identificador estable del objeto |
| `x`, `y` | float | Centro en píxeles de la imagen completa |
| `area`, `ellipticity`, `C`, `A`, `S` | float | Parámetros morfológicos |
| `score`, `s_lof`, `s_iso`, `s_morph` | float | Puntuación final y sus componentes |
| `neighbors` | lista de int | `oid` de los 8 vecinos más cercanos |
| `flags` | int | Bits de calidad (borde, saturación, solape) |

## Repo, tests y configuración

Proyecto Python local, sin publicar, con una CLI y la app.

```
roman-rarezas/
  pyproject.toml
  config/default.yaml    # parámetros
  config/vocab.yaml      # vocabulario cualitativo a umbrales
  src/rarezas/
    ingest/  detect/  filter/  embed/  morph/  score/
    llm/                 # proveedores y esquema de consultas
    cli.py               # rarezas run | eval
  app.py                 # Streamlit
  tests/fixtures/        # imagen sintética con objetos inyectados
  notebooks/
  results/               # comparación de modelos
```

**Stack:** Python 3.11+, `numpy`, `sep`, `scikit-learn`, `torch` (MPS) y `transformers` (DINOv2), `pyarrow`, `streamlit`, `pillow`, `httpx` (para `openai_compat`), `anthropic` y `pytest`.

**Configuración (`default.yaml`):** tamaño y solape de tile, umbral de detección, límites de filtrado, modelo de embedding, k de LOF, pesos de rareza, proveedor y modelo del LLM, y semilla.

**`rarezas eval`:** ejecuta las 20 consultas y las 20 explicaciones contra el proveedor configurado y escribe una fila por consulta en `results/` (consulta, filtro esperado y obtenido, proveedor, modelo, latencia).

**Tests**

- Imagen sintética con estrellas, galaxias elípticas y espirales (perfiles de Sérsic) y varios objetos "raros" inyectados (anillo, par fusionando, arco).
- Integración: los objetos inyectados quedan en el 5 % superior del ranking.
- Solape: un objeto cortado por el borde de dos tiles se detecta una sola vez.
- Reproducibilidad: dos ejecuciones con la misma semilla dan el mismo ranking.
- Validación del LLM: con un proveedor simulado, ningún filtro fuera del esquema llega a ejecutarse.

## Hitos

Cada hito produce algo ejecutable y responde a una de las preguntas del prototipo.

| # | Hito | Criterio de aceptación |
| --- | --- | --- |
| 1 | Esqueleto, CLI e imagen sintética | `rarezas run` genera `objects.parquet` sobre la imagen sintética |
| 2 | Teselado, detección y filtrado | Todos los objetos inyectados se detectan y ninguno aparece duplicado en el solape |
| 3 | Embeddings y puntuación de rareza | Inyectados en el 5 % superior; tiempo y memoria medidos en el M4 |
| 4 | Imagen real de Roman | Revisión manual de los 50 primeros: al menos 10 son interesantes |
| 5 | LLM: consultas en lenguaje natural | De 20 consultas, al menos 18 dan el filtro esperado y ninguna ejecuta un campo fuera del esquema |
| 6 | LLM: explicaciones | 20 explicaciones revisadas sin datos inventados |
| 7 | App Streamlit | Se navega el ranking, se abre un objeto y se busca en lenguaje natural |
| 8 | Comparación de modelos | Tabla de llama3.2:3b frente a un modelo de Copilot u OpenCode en `results/` |

El hito 4 es la puerta de decisión: si el ranking sobre una imagen real no supera el criterio, se revisan el filtrado y la normalización del recorte antes de seguir con el LLM y la app.

## Riesgos y preguntas abiertas

El riesgo principal es que el ranking premie artefactos en lugar de objetos astrofísicos; se mitiga con el filtrado y con la revisión manual del hito 4.

| Riesgo | Efecto | Mitigación |
| --- | --- | --- |
| Picos de difracción, bordes de mosaico y rayos cósmicos puntúan alto | Ranking dominado por falsos positivos | Filtro de borde y flags de calidad; revisión manual |
| DINOv2 no está entrenado con imágenes astronómicas | Embeddings poco discriminantes | Probar CLIP o un autoencoder propio y comparar con el criterio del hito 4 |
| "Raro" es relativo a una sola imagen | Resultados no comparables entre campos | Tomarlo como exploración, no como medida absoluta |
| Imágenes divulgativas con color y estiramiento no lineal | Parámetros morfológicos poco fiables | Usarlos para explicar, no como criterio principal |
| El LLM no respeta el esquema o inventa datos | Filtros erróneos o explicaciones falsas | Validación estricta, un reintento y solo datos de la ficha en la explicación |
| llama3.2:3b se queda corto con varios filtros | JSON válido pero filtros incompletos o erróneos | Salida restringida al esquema, ejemplos en el prompt y comparación con el modelo de la suscripción |
| OpenCode y Copilot CLI son agentes, no endpoints | Latencia de segundos, texto extra en la salida y consumo de cuota | Extraer y validar el JSON, cachear explicaciones y contar las llamadas antes de `rarezas eval` |
| Memoria de 16 GB | Fallo al cargar embeddings y LLM a la vez | Procesado por tiles y modelos cargados de uno en uno |

**Preguntas abiertas**

- ¿Qué ficheros de las primeras imágenes se pueden descargar (solo PNG y TIFF, o también FITS)?
- ¿Qué modelo concreto se pide a Copilot u OpenCode para la comparación y cuánta cuota de la suscripción se quiere gastar?
