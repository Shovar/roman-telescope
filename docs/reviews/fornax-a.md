# Revisión del hito 4 — Fornax A (recorte real)

- Imagen: `data/fornax_a_12000.jpg` (12000×7928, JPEG Roman público).
- Recorte: `4000,1964,4000,4000`.
- Run: `runs/fornax-a`, 20 000 objetos tras filtrado (`max_objects`).
- Hoja de contactos: `runs/fornax-a/top50.png` (+ `top50.csv`).
- Subconjunto revisado a mayor tamaño: `runs/fornax-a/interesting.png`.
- Tiempos (caché de embeddings ya poblada): cutout 40 s, embed 202 s, morph 2 s, score 8 s; RSS máx. 4,1 GB.

## Objetos del top 50

| # | oid | score | Qué se ve | Interesante | Artefacto |
|---|-----|-------|-----------|-------------|-----------|
| 1 | 33111 | 0.9999 | Núcleo de la galaxia gigante (Fornax A), halo liso | no | fragmento del mismo objeto que 33651/33653/33652 |
| 2 | 33651 | 0.9999 | Fragmento del bulbo, liso | no | ídem |
| 3 | 33653 | 0.9998 | Fragmento del bulbo con lane de polvo | no | ídem |
| 4 | 33652 | 0.9998 | Fragmento del bulbo | no | ídem |
| 5 | 21507 | 0.9996 | Estrella brillante con 4 picos de difracción | no | estrella |
| 6 | 41256 | 0.9995 | Estrella con picos sobre fondo rojo | no | estrella |
| 7 | 41253 | 0.9994 | Núcleo de la gigante con parches de polvo | no | parte de Fornax A |
| 8 | 21547 | 0.9993 | Disco/bulbo liso junto al núcleo | no | — |
| 9 | 39331 | 0.9984 | Galaxia de canto con compañera/estela brillante | **sí** | — |
| 10 | 21487 | 0.9957 | Disco de canto con bulbo | **sí** | — |
| 11 | 47828 | 0.9929 | Estrella con halo | no | estrella |
| 12 | 33526 | 0.9922 | Par de galaxias de canto muy próximas | **sí** | — |
| 13 | 122603 | 0.9910 | Dos estrellas brillantes con picos | no | estrella |
| 14 | 48278 | 0.9905 | Irregular azul difusa de bajo brillo superficial | **sí** | — |
| 15 | 117797 | 0.9899 | Galaxia compacta azul con halo/anillo | **sí** | — |
| 16 | 47823 | 0.9892 | Mancha tenue de 32 px | no | ruido |
| 17 | 82990 | 0.9885 | Irregular azul difusa | **sí** | — |
| 18 | 60668 | 0.9863 | Mancha de 24 px en el ruido | no | ruido |
| 19 | 135367 | 0.9842 | Galaxia de canto con lane de polvo y compañera roja | **sí** | — |
| 20 | 120577 | 0.9833 | Grupo: galaxia brillante + disco de canto con posible puente | **sí** | — |
| 21 | 120078 | 0.9831 | Elíptica con halo extendido/deformado | **sí** (moderado) | — |
| 22 | 132943 | 0.9826 | Par de galaxias en interacción | **sí** | — |
| 23 | 28577 | 0.9808 | Disco de canto con warp/cola | **sí** | — |
| 24 | 120583 | 0.9777 | Galaxia con arco/anillo y compañera | **sí** | — |
| 25 | 136373 | 0.9776 | Estrella con picos largos | no | estrella |
| 26 | 36341 | 0.9771 | Estrella con picos | no | estrella |
| 27 | 122786 | 0.9761 | Grumo tenue en ruido | no | ruido |
| 28 | 41302 | 0.9757 | Estrella con picos | no | estrella |
| 29 | 113684 | 0.9751 | Disco de canto con compañera/estela | **sí** | — |
| 30 | 41159 | 0.9745 | Mancha tenue | no | ruido |
| 31 | 122604 | 0.9737 | Dos estrellas con picos | no | estrella |
| 32 | 35097 | 0.9736 | Estrella con picos | no | estrella |
| 33 | 18311 | 0.9734 | Disco de canto cerca del borde del recorte | **sí** | borde negro |
| 34 | 120582 | 0.9732 | Arco/anillo (mismo objeto que 120583) | **sí** | duplicado |
| 35 | 33737 | 0.9727 | Mancha difusa tenue | no | ruido |
| 36 | 48729 | 0.9727 | Ruido con irregular tenue | no | ruido |
| 37 | 124659 | 0.9725 | Disco de canto grande y liso (S0) | **sí** | — |
| 38 | 78826 | 0.9722 | Galaxia difusa de cara con posible anillo exterior | **sí** | — |
| 39 | 113683 | 0.9716 | Estrella con picos en la esquina | no | estrella |
| 40 | 57812 | 0.9716 | Disco de canto tenue | **sí** (tenue) | — |
| 41 | 56087 | 0.9709 | Estrella con picos largos | no | estrella |
| 42 | 129997 | 0.9701 | Espiral barrada de cara | **sí** | — |
| 43 | 57987 | 0.9699 | Mancha tenue | no | ruido |
| 44 | 21390 | 0.9696 | Mancha tenue | no | ruido |
| 45 | 41909 | 0.9692 | Mancha azul compacta tenue | no | dudoso |
| 46 | 118165 | 0.9683 | Ruido | no | ruido |
| 47 | 117677 | 0.9679 | Par: disco de canto + compañera | **sí** | — |
| 48 | 39300 | 0.9667 | Disco de canto + compañera | **sí** | — |
| 49 | 135935 | 0.9662 | Estrella brillante + galaxia pequeña | no | estrella |
| 50 | 23756 | 0.9655 | Ruido/estrella tenue | no | ruido |

## Recuento y decisión

- **Interesantes: 21 de 50** (criterio del spec: ≥ 10). **La puerta se supera.**
  *Nota posterior:* esta cifra usa la etiqueta genérica original. Con la taxonomía observable (más abajo) el binario `positivo_raro` deja **19 de 50**, porque 120078 pasa a `elíptica` y 120582 a `duplicado 120583`. La puerta sigue superándose.
- Estrellas con picos: 12/50. El filtro de estrellas no las elimina porque los picos de difracción del JPEG estirado inflan el FWHM medido por SEP (mediana global 3,74 px; PSF real ≈ 2,8 px). No se han tocado los umbrales para no ajustarlos a esta imagen.
- Ruido de fondo: ~9/50 (manchas de 18–55 px en el fondo azul moteado del JPEG).
- Las 4 primeras posiciones son fragmentos de un mismo objeto (el núcleo de Fornax A) y 120582/120583 son el mismo arco: el top 50 contiene ~45 fuentes distintas como mucho.
- Los aciertos son los esperados en morfología: discos de canto con warp o lane de polvo, pares en interacción, irregulares de bajo brillo, una espiral barrada y un posible anillo.

**Decisión: avanzar al hito 5** (LLM + app). La contaminación por estrellas/ruido se mitiga en la explicación (el modelo puede etiquetar "probable estrella/artefacto") y, si molesta en la demo, se aborda después con un paso de calidad específico (detección de picos de difracción), sin reajustar los pesos del ranking a esta imagen.

## Pasada de corrección (posterior a la puerta)

Se revisaron las prioridades en este orden: fragmentación, estrellas, tope por flujo y validación. La referencia cuantitativa es `rarezas.regression` sobre las 50 filas de `fornax-a-labels.csv`, emparejadas por posición (los `oid` cambian con cada detección).

### 0. Taxonomía observable

Las etiquetas ya no son un veredicto genérico ("interesante") sino categorías observables, combinables con `+` cuando hay más de un rasgo. La primera del compuesto es la principal.

`canto`, `canto-warp`, `lane-polvo`, `interaccion`, `interaccion-posible`, `vecina`, `irregular`, `espiral`, `espiral-barra`, `compacta`, `eliptica`, `anillo`, `anillo-posible`, `difusa`, `estrella`, `ruido`, `duplicado`.

**`vecina`** solo significa que hay otra galaxia cerca; no afirma relación física. **`interaccion-posible`** indica proximidad o signos sugestivos (puentes, distorsiones, colas) que no se pueden confirmar con esta imagen.

Para las métricas de ranking se deriva **`positivo_raro`**: positivo si el objeto tiene `canto`, `canto-warp`, `lane-polvo`, `interaccion`, `interaccion-posible`, `irregular`, `espiral`, `espiral-barra`, `compacta`, `anillo` o `anillo-posible`; negativo si solo tiene `eliptica`, `difusa`, `estrella`, `ruido` o `duplicado`. `vecina` es un modificador y no basta por sí solo.

El remapeo de las 50 filas deja **19 positivos** (antes 21): 120078 pasa a `eliptica` (sin afirmar deformación) y 120582 a `duplicado 120583`. Los dos casos dudosos (41909 y 23756) pasan a `ruido`. Baseline: precisión@50 0,36, recall 19/19.

### 1. Fragmentación

- **`deblend_cont` no sirve aquí.** Barrido 0,005→0,1: los fragmentos junto a objetos grandes *suben* de 23 a 61 y la cobertura de etiquetas baja de 50/50 a 36/50, porque SEP fusiona pares reales en interacción. Se mantiene 0,005.
- **La premisa de `2,5×Kron` no se cumple en esta imagen.** El radio de Kron de SEP es de cuantil, no de extensión: el núcleo de Fornax A tiene Kron 1,6 px frente a un radio de huella de 60 px. Con 2,5×Kron ningún fragmento entraba en la elipse (estaban a 33–68 px).
- **Solución: contención sobre `max(kron, radio de huella)`**, escala 1,0. Agrupa 268 objetos (1,3 %); los 4 fragmentos revisados pasan a ser hijos del núcleo. Cada miembro conserva su recorte y su score; solo el ranking del informe colapsa a un grupo (`group_score = max(miembro)`).
- **Resultado:** los 4 fragmentos dejan de ocupar 4 puestos (composición `duplicado` solo por el par 120582/120583) y se retienen **19/19 raros** (recall 1,00). Precisión@50 0,36, dentro del ruido de semillas (0,34–0,40): la agrupación es neutra en precisión, como se esperaba; su valor está en que un mismo objeto ya no ocupa varios puestos.
- **Lección de implementación:** el recorte de grupo no debe alimentar el embedding. Al hacerlo, cambiaban ~300 vectores y con ellos LOF/aislamiento de 14.000 objetos, y el top-50 se barajaba. El embedding usa siempre el recorte individual; el recorte de unión se guarda aparte (`group_<oid>.png`) solo para mostrar el grupo.

### 2. Estrellas con picos

Se probaron, sobre las 50 filas revisadas, todas las características razonables y **ninguna separa estrellas de galaxias interesantes en este JPEG**:

| Característica | Estrellas (p10–p90) | Interesantes (p10–p90) |
|---|---|---|
| `r50` (SEP, 50 % de flujo) | 1,4–10,4 px | 2,4–9,8 px |
| FWHM del núcleo | 5,7–22,9 px | 4,8–16,6 px |
| ratios radiales f2/f5, f5/f10 | 0,18–0,55 / 0,30–0,68 | 0,18–0,48 / 0,31–0,66 |
| contraste axial por rayo (p90) | 0,80–1,92 | 1,00–2,24 |
| elipticidad | 0,01–0,51 | 0,02–0,67 |

- Los picos **no están a ángulos fijos**: cada estrella tiene 6–8 picos en orientaciones distintas y algunas solo un halo.
- La simetría axial (θ frente a θ+180°) tampoco discrimina: los discos galácticos son suaves y simétricos, y los brazos no. La estrella más espicada da 0,76 y una galaxia interesante da 6,01.
- **kNN sobre el embedding DINO** (`p_star`): separa estrellas de galaxias cuando se mide en su dominio. En las 150 filas etiquetadas de los puestos 51–300, AUC estrella frente a positivo **0,963** y estrella frente a ruido 0,861. Aplicado a *todo* el ranking empeora el top-50:

| configuración | interesantes en top-50 | recall | estrellas en top-50 | precisión |
|---|---|---|---|---|
| sin penalización | 20 | 1,00 | 10 | 0,40 |
| k=8, τ=0,5 (mejor) | 16 | 0,81 | 2 | 0,32 |
| k=3, τ=0,05 (por defecto) | 11 | 0,57 | 0 | 0,22 |

La razón es estructural: en la primera página **todos los positivos revisados ya están dentro** (recall 1,00), así que el hueco que deja una estrella expulsada lo ocupa un vecino sin etiquetar, no un positivo.

**Decisión:** re-rank **con puerta** (`star.penalty: true`, `star.rerank_from: 51`, `star.alpha: 0,5`). Los primeros 50 puestos no se mueven; de ahí en adelante el orden es `score × (1 − α·p_star)`. El run `fornax-a8` conserva los mismos 50 grupos (precisión 0,36, recall 19/19) y en la ventana 51–300:

| métrica (150 etiquetados de 51–300) | sin re-rank | con re-rank |
|---|---|---|
| positivos en las 20 primeras | 0,25 (5/20) | 0,35 (7/20) |
| positivos en las 50 primeras | 0,24 (12/50) | 0,34 (17/50) |
| estrellas en las 50 primeras | 3 | 0 |

Con 10 semillas de IForest la mejora es **10/10** (Δ@20 +0,135 de media, mínimo +0,10), por encima del ruido de base. La ventana 51–300 es dura por sí misma: 110 de sus 150 objetos revisados son ruido.

### 3. Tope por flujo (solo documentación)

Medición sobre el recorte: 136.377 detecciones → 105.515 tras deduplicar → 58.366 tras filtros → **20.000 conservadas**. El corte de flujo (543,1) descarta 38.366 objetos con `npix` mediana 9, p99 27 y máximo 49; **ninguno con `npix ≥ 100`**. Las 24 mayores descartadas (35–49 px) son fuentes débiles y compactas. Como el flujo escala con el área, el tope conserva todo lo extendido (anillos, arcos, colas) en este recorte. **Limitación aceptada:** se pierden fuentes compactas débiles por debajo de ese flujo; no afecta a la morfología rara de la revisión.

### 4. Validación

- **Otra región** (`8000,2000,4000,4000`, run `fornax-b1`): top-20 con ~8 objetos interesantes (discos de canto, galaxias de cara, una raya roja), 3 estrellas y el resto ruido. Precisión ≈0,4, la misma que en Fornax A. El ranking generaliza; los tipos de acierto son los mismos.
- **Malla de fondo** (comprobación del tope): con `background_box` 64/128/256 la cobertura de las 50 etiquetas es 50/50, 41/50 y 42/50. Una malla mayor **absorbe** estructura débil extendida; 64 es la mejor opción y confirma que el tope por flujo no oculta objetos extendidos en este recorte.

### 5. Ruido de base y penalizaciones de ranking

Antes de comparar cambios futuros hay que saber cuánto se mueve la métrica sola. Con 10 semillas de IForest (`score.iforest_seed`), precisión@50 entre **0,34 y 0,40** (σ=0,018, rango 0,06) e interesantes entre 17 y 20. **Ninguna diferencia menor de ~0,06 es interpretable**; 0,42→0,40 cae dentro de ese ruido.

Con eso medido se probaron dos penalizaciones blandas sobre el ranking (sin tocar detección ni tope):

- **S/N de pico** (pico menos cielo local, entre σ de MAD): no separa. En Fornax A, ruido 12,9 mediana frente a interesantes 13,7, rangos solapados por completo; en la región externa, 53,6 frente a 48,4. Descartada.
- **Compacidad + tamaño** (`C` alto y `npix` bajo): separa en mediana (ruido C≈3,7 frente a interesantes 2,5–3,0) pero con solape. Barrido `score × (1 − p)`: el ruido baja de 9 a 3 en el top-50, pero los interesantes bajan de 20 a 15 y la precisión cae 0,04–0,09. Al sacar un ruido del top entra otro. Descartada.
- El término `s_morph` actual premia cualquier morfología extrema, compacidad de artefacto incluida. Es una debilidad conocida del diseño, pero corregirla exige otra señal de rareza, no un umbral.

**`p_star` es además un campo de ficha** (mediana: estrellas 0,88; raros 0,24; otros negativos 0,41; solo 715 de 20.000 objetos superan 0,8). La explicación puede decir "podría ser una estrella (kNN 0,88)" sin que el LLM decida el score.

Las etiquetas están en `docs/reviews/fornax-a-positivos.png` (positivos y dudas ampliados) para revisión humana: todas las métricas dependen de ellas. El par 120582/120583 sigue ocupando dos puestos porque la contención no los une: son dos piezas del mismo arco ninguna de las cuales contiene a la otra, y el `duplicado` es una decisión de etiqueta, no una regla geométrica.

La ventana 51–300 ya está etiquetada (150 objetos, `docs/reviews/fornax-a-top300-labels.csv`; hoja en `fornax-a-top300-labeling.html`, regenerable con `uv run python scripts/make_label_sheet.py`). Es la que mide el re-rank sin el sesgo del top-50: 30 positivos, 10 estrellas y 110 ruidos.


| corrección | resultado |
|---|---|
| taxonomía | categorías observables + `positivo_raro`; 19 positivos, 120078 elíptica, 120582 duplicado |
| fragmentación | contención `max(kron, huella)`: 4 fragmentos → 1 grupo, recall 19/19, precisión 0,36 |
| estrellas | kNN con puerta desde el puesto 51: top-50 intacto, +0,10 de precisión en 51–300 (10/10 semillas) |
| tope por flujo | documentado: descarta solo fuentes compactas débiles (`npix ≤ 49`) |
| validación | otra región ≈0,4 de precisión; malla 64 confirmada |


