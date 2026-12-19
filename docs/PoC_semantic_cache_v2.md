# Caché semántica genérica v2 (1536D, int8) + caché exacta en REPL

**Fecha:** 18 Dic 2026 · **Motor:** `qwen-geometric` (`--repl-json`, `--cache-table`)

## 1. Cambios implementados
- **Caché exacta en memoria (REPL):** en `--repl-json`, un prompt de texto
  idéntico ya respondido devuelve `decision="EXACT_CACHE_HIT"` con **latencia
  ≈0 ms, sin prefill ni decode**. Verificado: mismo prompt 1.ª vez 3283 ms,
  2.ª vez 0.000 ms, respuesta idéntica; 3.er prompt distinto 2098 ms (con
  caché de prefijo KV).
- **Formato `SGCACH16` (int8 + escala):** vectores unitarios centrados
  cuantizados a int8 (`q ∈ [-127,127]`, escala `max|v|/127`), 1536 B/entrada
  vs 12.288 B en double (`SGCACH15` sigue soportado). `models/sg_cache_v2.bin`
  para las 6 entradas canónicas: **23 KB vs 86 KB** (incluye `μ_global` de
  12 KB; la parte por entrada baja ~8×). Verificado `CACHE_HIT` canónico
  `score=1.0008` (redondeo de cuantización) y paráfrasis `0.8474` ≈ 0.8467
  original.
- `scripts/build_catalog.py` ahora escribe `SGCACH16` cuantizado.

## 2. Validación ampliada (18 paráfrasis + 24 negativas duras)

Script: `benchmarks/poc_semantic_cache_v2/test_expanded.py`
Catálogo: 6 entradas (A_contrato, A_finiquito, B_hipertension, B_diabetes,
C_puntero, C_template). 18 paráfrasis (3 por entrada) + 24 negativas
(12 mismo dominio distinta intención + 12 OOD).

Resultados:
- **Top-1 de paráfrasis: 16/18 (88,9%)**.
- Similitud target de paráfrasis: min +0,3025 · media +0,6807 · max +0,9657.
- `max_sim` de negativas: min +0,1399 · media +0,2898 · **max +0,7323**.

| Umbral | Hit rate paráfrasis | Falsos positivos | Balanced acc |
|---:|---:|---:|---:|
| 0,55 | 16/18 (88,9%) | 2/24 (8,3%) | 90,5% |
| 0,60 | 14/18 (77,8%) | 2/24 (8,3%) | 85,7% |
| 0,65 | 9/18 (50,0%) | 1/24 (4,2%) | 76,2% |
| **0,70** | 8/18 (44,4%) | **1/24 (4,2%)** | 73,8% |
| 0,75 | 7/18 (38,9%) | **0/24 (0%)** | 73,8% |
| 0,80 | 5/18 (27,8%) | 0/24 (0%) | 69,0% |

**Hallazgo crítico:** el umbral 0,70 usado antes **sí tiene un falso positivo
en set ampliado**: la consulta `"¿Cómo se define un concept en C++20?"` (tema
distinto) da `+0,7323` contra `C_template` y devolvería una respuesta
equivocada. La muestra original de 10 negativas era demasiado fácil. No hay
umbral con hit alto y 0 FP: 0,75 elimina los FP pero solo cachea 7/18
paráfrasis; 0,55 cachea 16/18 pero con 2 FP. El descriptor `h_0` (último token
post-norm) se sesga por el cierre sintáctico de la pregunta ("...C++?"), no
solo por la intención.

## 2b. v3 híbrida (SGCACH17): guarda léxica sobre el coseno

Implementado en `semantic_cache.cpp`/`.hpp` (`lookup(hidden_norm, query_text)`):
- Formato `SGCACH17`: agrega el texto del prompt canónico por entrada.
- Regla híbrida: `CACHE_HIT` si `cos >= 0.85` **o** (`cos >= 0.55` y
  Jaccard de tokens de contenido `>= 0.20`). Los tokens de contenido se
  extraen en C++ (minúsculas, stopwords, len>=3).
- `models/sg_cache_v3.bin`: 23,3 KB (misma info + prompts; int8).
- `scripts/build_catalog.py` emite `SGCACH17`.

Prueba **ejecutando el binario real** sobre el set ampliado
(`benchmarks/poc_semantic_cache_v2/hybrid_results.txt`):

| Versión | Umbral/regla | Paráfrasis hit | Correctos | Falsos positivos |
|---|---|---:|---:|---:|
| v2 (solo coseno) | cos >= 0.70 | 8/18 (44,4%) | 8/8 | **1/24** (concept C++20→C_template) |
| v2 (solo coseno) | cos >= 0.75 | 7/18 (38,9%) | 7/7 | 0/24 |
| **v3 híbrida** | cos>=0.85 o (cos>=0.55 y Jaccard>=0.20) | **10/18 (55,6%)** | **10/10** | **0/24** |

Verificado caso a caso: el falso positivo `"¿Cómo se define un concept en
C++20?"` (score 0.7328) ahora **miss**; la paráfrasis `"¿Qué es un contrato de
trabajo y qué implica en Chile?"` (score 0.8330, Jaccard 0.38) hace **HIT**;
paráfrasis con sinónimos sin solape léxico (p. ej. `"presión arterial alta"`
vs `"hipertensión"`) quedan conservadoramente en miss.

## 2c. v3.1: normalización de acentos + stemming ligero en la guarda léxica

`lexical_tokens()` ahora normaliza vocales acentuadas/ñ UTF-8 a ASCII y aplica
stemming plural conservador (`-es`/`-s` para palabras de >4 letras). El umbral
Jaccard se mantiene en 0.20 (margen seguro vs negativas; bajar a 0.15 subiría
a 14/18 pero el máximo léxico de negativas es 0.143, demasiado ajustado).

Prueba ejecutando el binario real sobre el mismo set ampliado
(`benchmarks/poc_semantic_cache_v2/hybrid_results_v3stem.txt`):

| Versión | Paráfrasis hit | Correctos | Falsos positivos |
|---|---:|---:|---:|
| v2 coseno 0.70 | 8/18 | 8/8 | 1/24 |
| v3 híbrida sin stemming | 10/18 | 10/10 | 0/24 |
| **v3.1 híbrida + stemming** | **12/18 (66,7%)** | **12/12** | **0/24** |

Mejoras concretas (sección histórica v3.1, luego superada por 2f/2g): se
recuperan paráfrasis como `"Explícame cómo se manifiesta la hipertensión
arterial."` y `"¿Cómo funcionan los templates en C++23?"`. Las paráfrasis con
sinónimos puros (`presión arterial alta` ↔ `hipertensión`) siguen quedando
fuera de forma conservadora.

## 2d. v3.2: evaluación híbrida por entrada (no solo sobre el top-1 coseno)

Antes la guarda léxica se evaluaba solo contra la entrada de mayor coseno; si
el coseno elegía la entrada equivocada con solape léxico bajo, se perdía un
hit correcto. Ahora `lookup()` evalúa **todas las entradas**: una entrada
califica si `cos>=0.85` o (`cos>=0.55` y Jaccard léxico>=0.20); entre las
calificadas gana la de mayor coseno. Si ninguna califica, miss.

Prueba con binario real (`hybrid_results_v32_perentry.txt`):

| Versión | Paráfrasis hit | Correctos | Falsos positivos |
|---|---:|---:|---:|
| v2 coseno 0.70 | 8/18 | 8/8 | 1/24 |
| v3 híbrida top-1 | 10/18 | 10/10 | 0/24 |
| v3.1 + stemming top-1 | 12/18 | 12/12 | 0/24 |
| **v3.2 + por entrada** | **13/18 (72,2%)** | **13/13** | **0/24** |

Caso recuperado: `"¿Cuáles son los requisitos legales de un finiquito en
Chile?"` → coseno top-1 erraba a `A_contrato`, pero `A_finiquito` califica por
léxico (Jaccard 0.57, cos 0.592) → `CACHE_HIT` correcto en `A_finiquito`.

Misses restantes (5/18): 2 por sinónimos sin solape (`presión arterial alta`
↔ `hipertensión`), 2 por coseno bajo (<0.55) del descriptor `h_0`
(`¿Cómo se trata la diabetes mellitus tipo 2?` 0.35; `¿Qué son las plantillas
o templates de C++23?` 0.30) y 1 por Jaccard 0.17 < 0.20 (`¿Qué debe contener
un finiquito de trabajo?`). No se bajó el umbral a 0.15 porque el máximo
léxico de las 24 negativas es 0.143 (margen nulo).

## 2e. v3.3: léxico de sinónimos normalizado en la guarda léxica

`lexical_tokens()` incorpora un pequeño mapa de equivalencias (demo, ampliable):
`presión/arterial→hipertensión`, `laboral→trabajo`, `plantilla→template`,
`documento→requisito`. Validación con el binario real
(`hybrid_results_v33_synonyms.txt`):

| Versión | Paráfrasis hit | Correctos | Falsos positivos |
|---|---:|---:|---:|
| v2 coseno 0.70 | 8/18 | 8/8 | 1/24 |
| v3.1 + stemming | 12/18 | 12/12 | 0/24 |
| v3.2 + por entrada | 13/18 | 13/13 | 0/24 |
| **v3.3 + sinónimos** | **16/18 (88,9%)** | **16/16** | **0/24** |

Los únicos 2 misses restantes son por **coseno bajo del descriptor `h_0`**
(<0.55): `"¿Cómo se trata la diabetes mellitus tipo 2?"` (0.35) y `"¿Qué son
las plantillas o templates de C++23?"` (0.30). Ninguna negativa cruza ni el
umbral coseno ni la guarda léxica.

## 2f. v3.4: regla de tres bandas (recupera los 2 misses por coseno bajo)

Se añade una tercera banda a la guarda híbrida:
`(cos >= 0.25 && Jaccard léxico >= 0.40)` además de `cos>=0.85` y
`(cos>=0.55 && Jaccard>=0.20)`. Cubre paráfrasis con fuerte solape léxico
donde `h_0` se desplaza por el cierre sintáctico (`cos 0.30–0.35`).

Validación binario real (`hybrid_results_v34_3bandas.txt`):

| Versión | Paráfrasis hit | Correctos | Falsos positivos |
|---|---:|---:|---:|
| v2 coseno 0.70 | 8/18 | 8/8 | 1/24 |
| v3.3 + sinónimos | 16/18 | 16/16 | 0/24 |
| **v3.4 tres bandas** | **18/18 (100%)** | **18/18** | **0/24** |

Casos recuperados: diabetes (`cos 0.35, Jaccard 0.40`) y plantillas/templates
C++23 (`cos 0.30, Jaccard 0.67`). **Caveat:** el set de negativas es de 24;
la banda baja (`cos≥0.25 && Jaccard≥0.40`) debe validarse con un corpus más
grande antes de producción; el margen de coseno mínimo (0.30) es estrecho.

## 2g. Validación grande (42 paráfrasis + 52 negativas duras): REFUTA el auto-hit semántico

Se amplió el set con 24 paráfrasis nuevas y 28 negativas adversariales que
comparten léxico pero cambian intención/especificidad (p. ej. "template en
C++17" vs "C++23", "síntomas de la diabetes" vs "síntomas de hipertensión",
"tratamiento para la gastritis" vs "diabetes", "puntero en C" vs "C++").
Script: `benchmarks/poc_semantic_cache_v2/test_large.py`; evidencia en
`h0_large/`, `large_para.npy`, `large_neg_prompts.tsv`.

**Resultado v3.4 (3 bandas + sinónimos):**
- 40/42 paráfrasis aceptadas (todas correctas), pero **16/52 falsos positivos**.
- Ejemplos de FP: "¿Qué es un template en C++17?" → `C_template` C++23
  (cos 0.987); "¿Qué es un puntero en C?" → `C_puntero` C++ (cos 0.963);
  "¿Qué síntomas tiene la diabetes tipo 2?" → `B_hipertension` (cos 0.721);
  "¿Cuál es el tratamiento para la gastritis?" → `B_diabetes` (cos 0.896).
- **Ningún umbral de coseno separa**: curvas sobre el set grande:
  `cos>=0.70`: 19/42 hits, 10/52 FP; `>=0.80`: 10/42, 5/52;
  `>=0.85`: 6/42, 5/52; `>=0.90`: 2/42, 3/52; `>=0.95`: 1/42, 2/52;
  `>=0.99`: 0/42, 0/52.
- El descriptor `h_0` (último token post-norm) codifica sobre todo el cierre
  de la pregunta, no la intención ni la especificidad; dos preguntas sobre
  temas distintos con el mismo molde ("¿Qué es un X en Y?") colisionan.

**Conclusión:** la caché semántica con `h_0` **no es apta para auto-hit**
(respuesta directa sin generación). Los aciertos previos 18/18 eran
sobreajuste al set pequeño. Para producción de bajo riesgo:
- **Caché exacta** (texto idéntico) es la única lossless (0 ms, 0 FP).
- Caché semántica solo como **sugerencia/borrador** con verificación por Qwen
  o aprobación humana; o rediseñar el descriptor (intención + especificidad,
  p. ej. último hidden de las tokens de contenido, atención al sintagma, o
  embeddings de un encoder de intención) y re-validar con negativas duras.

## 3. Recomendación para recursos (actualizada tras 2g)
- Usar **caché exacta** como única vía de auto-hit (lossless, 0 ms, 0 FP);
  implementada en `--repl-json`.
- **NO usar auto-hit de caché semántica `h_0`** con la regla v3.4: en el set
  grande da 16/52 FP y ningún umbral de coseno separa (ver 2g). Solo serviría
  como borrador verificado por Qwen o con aprobación humana, o rediseñando el
  descriptor de intención/especificidad y revalidando.
- Endurecimiento implementado: `--cache-threshold > 0.85` desactiva las bandas
  léxicas y exige `cos >= threshold`; el gate OOD se evalúa antes de la caché
  y restringe los hits al dominio permitido; tablas con `hidden_dim` distinto
  fallan al cargar (no fail-open).
- Evidencia reproducible de 2g: `benchmarks/poc_semantic_cache_v2/eval_large.py`
  sobre `large_para.npy`, `large_para_prompts.tsv`, `large_neg_prompts.tsv` y
  `h0_large/` (salida en `eval_large_results.txt`).
