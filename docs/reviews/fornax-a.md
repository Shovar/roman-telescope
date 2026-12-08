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
- Estrellas con picos: 12/50. El filtro de estrellas no las elimina porque los picos de difracción del JPEG estirado inflan el FWHM medido por SEP (mediana global 3,74 px; PSF real ≈ 2,8 px). No se han tocado los umbrales para no ajustarlos a esta imagen.
- Ruido de fondo: ~9/50 (manchas de 18–55 px en el fondo azul moteado del JPEG).
- Las 4 primeras posiciones son fragmentos de un mismo objeto (el núcleo de Fornax A) y 120582/120583 son el mismo arco: el top 50 contiene ~45 fuentes distintas como mucho.
- Los aciertos son los esperados en morfología: discos de canto con warp o lane de polvo, pares en interacción, irregulares de bajo brillo, una espiral barrada y un posible anillo.

**Decisión: avanzar al hito 5** (LLM + app). La contaminación por estrellas/ruido se mitiga en la explicación (el modelo puede etiquetar "probable estrella/artefacto") y, si molesta en la demo, se aborda después con un paso de calidad específico (detección de picos de difracción), sin reajustar los pesos del ranking a esta imagen.
