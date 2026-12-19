# Perfil de recursos — Qwen2.5-1.5B-Instruct (CPU, Q4_K_M vs Q3_K_M vs Q2_K)

**Fecha:** 18 Dic 2026
**Motor:** `qwen-geometric` (FFN fusionado + atención QKV fusionada integrados)
**Hardware:** Intel i7-10510U (4C/8T, L3 8 MB)
**Prompt:** "Explícame cómo funciona un contrato de trabajo en Chile" · `--chat -t 0 -n 64`
**Script/evidencia:** `benchmarks/resource_profile/run_profile.py` y `results.tsv`

> Nota de ruido: el CPU móvil tiene turbo variable; los ms/token absolutos
> varían fuerte entre corridas (el mismo Q4_K_M dio 94–145 ms/tok en esta
> sesión). Las deltas de velocidad entre Q4 y Q3 **no son concluyentes** con
> 3 rondas; las de RSS y PPL sí son estables/reproducibles.

## 1. Mediana por modelo (3 rondas alternadas, `--ctx 2048` default)

| Modelo | RSS pico real | Decode ms/tok | tok/s | PPL_base | attn | ffn | logits |
|---|---:|---:|---:|---:|---:|---:|---:|
| **Q4_K_M** (1.06 GB) | **1217,3 MB** | 136,4 | 5,88 | **1,5460** | 23,2 | 90,4 | 17,4 |
| **Q3_K_M** (876 MB) | **1033,1 MB** | 122,8 | 5,67 | **1,5477** | 18,8 | 85,3 | 13,8 |
| **Q2_K** (712 MB) | **869,4 MB** | 247,9 | 2,73 | **2,0397** | 32,9 | 196,5 | 14,0 |

Delta vs Q4_K_M:
- **Q3_K_M:** RSS **−15,1%**, PPL **+0,1%** en este prompt (antes en otro
  benchmark había dado +3,4%; medir con más prompts/corpus), velocidad sin
  veredicto por ruido (en estas rondas salió más rápido, pero el doc previo
  la daba ~+5% más lenta).
- **Q2_K:** RSS **−28,6%**, pero PPL **+31,9%** y decode **+81,8% más lento**
  (el kernel Q2_K es costoso). Descartado para uso general.

## 2. Ahorro de RAM gratis: bajar `--ctx`

El KV cache se reserva con `model->max_context = ctx` (default **2048**).
Medición con `--ctx 256` (mismo prompt, `-n 64`, PPL idéntico):

| Modelo | RSS default (ctx 2048) | RSS ctx 256 | Ahorro |
|---|---:|---:|---:|
| Q4_K_M | 1217,3 MB | **1118,9 MB** | **−98 MB** |
| Q3_K_M | 1033,1 MB | **935,1 MB** | **−98 MB** |

**Implicancia:** ~100 MB de RSS se van en KV cache de contexto que no se usa.
Para sesiones cortas/edge conviene fijar `--ctx` justo por encima de
`prompt + max_tokens`; para contexto largo, evaluar KV cache cuantizado o
por capas.

## 3. Lectura de recursos (actualizada)
- **Q4_K_M + `QGEO_TIE_EMBED=1` es el mejor punto RAM/calidad actual**:
  RSS 992 MB con `--ctx 256` y +8/50 hechos vs Q3_K_M (ver 3c).
- **Q3_K_M** −15% RSS (935 MB) pero −8/50 hechos; **Q2_K** descartado
  (20/50 hechos, PPL +32%, 2× más lento); **Q4_K_S** −18 MB y PPL +7.9%,
  descartado; **Q3_K_S** coherente en 1 prompt pero sin evaluar en 50 hechos
  y sin kernel batcheado Q3_K.
- El **RSS ≈ peso del modelo + ~130 MB** de runtime (KV cache + buffers); con
  `--ctx 256` baja a ~+60 MB sobre el peso.
- Palancas de recursos vigentes, en orden de retorno esperado:
  1. `QGEO_TIE_EMBED=1` en Qwen2.5‑1.5B: −127 MB RSS sin pérdida (usar
     output Q6_K como embedding y no cargar token_embd Q4_K).
  2. `--ctx` ajustado al caso (hasta −98 MB ya medido, 0% calidad).
  3. Caché exacta REPL (0 ms) + caché de prefijo KV LCP (lossless); la caché
     semántica `h_0` NO se usa para auto-hit (refutada, 16/52 FP).
  4. Prefill FFN: Fase A fusionada y Fase B de kernel AVX2 (pendiente).
  5. Speculative n-gram opt-in/adaptativo solo en cargas repetitivas.
  6. Gate OOD/steering: fuera del objetivo de recursos (gate opcional antes
     del decode).

## 3b. Nuevas variantes cuantizadas (Q4_K_S / Q3_K_S) y corrección de calidad

Generadas con `/usr/local/lib/ollama/llama-quantize --allow-requantize` desde
Q4_K_M (`models/qwen15-Q4_K_S.gguf`, `models/qwen15-Q3_K_S.gguf`).
Perfil rápido con `--chat --ctx 256 -t 0 -n 32` (un prompt; orientativo):

| Modelo | Tamaño pesos | RSS pico | PPL_base prompt | decode | Salida |
|---|---:|---:|---:|---:|---|
| Q4_K_M | 1060 MiB | 1119 MB | 1,546 | 97,7 ms/tok | coherente |
| Q4_K_S | 1016 MiB | 1101 MB | 1,668 (+7,9%) | 69,7 ms/tok | coherente |
| Q3_K_M | 876 MiB | 935 MB | 1,548 | 136,7 ms/tok | coherente |
| Q3_K_S | 816 MiB | 896 MB | 1,396* | 81,0 ms/tok | coherente |

\* PPL_base es autoperplejidad de la respuesta generada, no PPL de corpus;
no comparable entre prompts distintos. La velocidad tiene ruido turbo.
Q4_K_S ahorra solo ~18 MB vs Q4_K_M y no es atractivo; **Q3_K_S** baja a
816 MiB (−23% vs Q4_K_M) y ~896 MB RSS (−20%), candidato si la evaluación de
hechos lo respalda. Nota: Q4_K_S/Q3_K_S se re-cuantizaron desde Q4_K_M con
`--allow-requantize` (peor caso de calidad que partir de F16/BF16).
Además, en `results.tsv` la salida de Q2_K falló semánticamente el prompt
("no puedo producir contenido sobre temas políticos..."), reforzando su
descarte.

**Corrección importante de calidad (datos existentes de `qwen-quant-lab`):**
en su benchmark de 50 hechos (greedy, 4 hilos), Q3_K_M obtuvo **27/50**
vs Q4_K_M **35/50** (−8 hechos) y Q2_K 20/50 (−15). Mi recomendación previa de
Q3_K_M basada en un solo PPL era optimista: **Q3_K_M NO es equivalente en
calidad**. Para uso general con retención de hechos, Q4_K_M es el baseline
seguro (+ RAM); Q3_K_M/Q3_K_S solo si la restricción de RAM manda y se acepta
pérdida, y Q3_K_S debe medirse con el mismo benchmark de 50 hechos antes de
adoptarlo.

## 3d. Fase A + probe Fase B (prefill) — resultados medidos

A/B intercalado 5 rondas, Q4_K_M + `QGEO_TIE_EMBED=1`, `--ctx 256`, `-t 0`,
`-n 1 -v`, prompt chat ~40 tokens, warmup previo. Todos los configs dieron
hash de salida idéntico (`9354d1e59a…`), o sea lossless.

| Config | Prefill mediana | FFN mediana | Nota |
|---|---:|---:|---|
| batch32, threads8, MR8 | 1542,6 ms | 1311,6 ms | base Fase A |
| **batch32, threads8, MR4** | **1160,5 ms** | **981,7 ms** | **−24,8%** vs MR8 |
| batch64, threads8 | 1709,4 ms | 1470,6 ms | peor que b32 (presión L3) |
| batch32, threads4 | 1871,6 ms | 1590,7 ms | peor que t8 en esta sesión |
| batch64, threads4 | 2109,6 ms | 1798,3 ms | peor |

Decisiones:
- **MR=4 por defecto** en `dot_q4_k_q8_m`/`dot_q6_k_q8_m` (menos spilling YMM
  en Q6_K: 19 > 16 registros); `QGEO_DOT_MR=8` revierte al camino viejo.
- **`prefill_batch=32` por defecto** (b64 empeoró con Fase A por buffers
  `b_gate_/b_up_/b_inter_` ~6,9 MB con M=64 sobre L3 8 MB); `QGEO_PREFILL_BATCH`
  permite override.
- `QGEO_THREADS=8` se mantiene en esta sesión (decide el benchmark; los
  resultados de 4 vs 8 varían con turbo).
- Fase A fusionó QKV y Gate+Up+SwiGLU en `forward_layer_batch` con cuantización
  única de `b_norm_` y `matmul_batch` sin `Y.assign(0)`.
- **Fase B implementada (kernels dinámicos Q4_K/Q6_K, `QGEO_DOT_DYN=1`,
  activado por defecto para M≥8):** un solo desempaquetado de cada bloque de
  pesos por fila reutilizado para las M activaciones, con acumuladores en
  stack/L1; salida bit-idéntica (`hash 9354d1e59a…`). A/B 5 rondas:
  prefill mediana **1180,2 ms vs 1248,4 ms** (MR=4) = **−5,5%** adicional
  (FFN 1000,9 vs 1048,5 ms). `QGEO_DOT_DYN=0` desactiva el camino dinámico.
  El win restante de un layout `xq_blk` explícito en L1d/acumulación int32
  por superbloque queda como refinamiento opcional (retorno esperado menor).

## 3e. Benchmark de 50 hechos sobre el motor (protocolo qwen-quant-lab)

Script `benchmarks/resource_profile/eval_facts_engine.py` (mismo set
`capitales.tsv`, misma pregunta y criterio estricto/alias que eval_facts.py,
vía `--repl-json`, 8 tokens, chat, ctx 256):

| Config | Estricta | Alias | p50 por hecho | Total 50 |
|---|---:|---:|---:|---:|
| **Q4_K_M + `QGEO_TIE_EMBED=1`** | **35/50** | **38/50** | **864 ms** | **45,9 s** |
| Q3_K_M + tie | 28/50 | 31/50 | 1133 ms | 60,1 s |
| Q3_K_S + tie | 23/50 | 26/50 | 1326 ms | 71,9 s |
| Q3_K_S sin tie | 23/50 | 26/50 | 1316 ms | 68,7 s |

Conclusiones:
- **Tie embedding es lossless en calidad**: Q4_K_M_tie iguala exactamente el
  baseline de qwen-quant-lab (35/50 estricto, 38/50 alias) y ahorra ~127 MB
  de RSS (992 MB con ctx 256).
- **Q3_K_M/Q3_K_S quedan descartados para uso general**: Q3_K_M pierde 7
  hechos y es ~31% más lento por hecho (prefill Q3_K sin kernel batcheado);
  Q3_K_S pierde 12 hechos y es ~53% más lento. El ahorro de RSS (~60–100 MB
  vs Q4 tie) no compensa calidad ni latencia. Tie embed no recupera la
  pérdida de 3 bits (mismo 23/50 en Q3_K_S).
- **Configuración recomendada de mínimos recursos con calidad:** Q4_K_M +
  `QGEO_TIE_EMBED=1`, `--ctx` ajustado (256 para sesiones cortas) y MR=4;
  RSS ~992 MB, prefill chat ~1.06–1.16 s, p50 hecho legal/capital ~864 ms.

## 3f. Comparación externa vs llama.cpp (ollama build)

`llama-server` instalado en `/usr/local/lib/ollama/llama-server` (ollama
0.31.2, build cb295bf59). Script:
`benchmarks/resource_profile/bench_external_llama.py`.
Mismo modelo Q4_K_M, prompt chat legal ("Explícame cómo funciona un contrato
de trabajo en Chile"), `n=64`, `ctx=256`, `-t 0`, `threads=8`, 3 rondas tras
warmup.

| Motor | RSS pico (VmHWM) | Decode puro | Prompt/prefill | Total por request |
|---|---:|---:|---:|---:|
| **`qwen-geometric` + `QGEO_TIE_EMBED=1`** | **992,6 MB** | **75–78 ms/tok (~13 tok/s)** | 1,17–1,28 s (40 tokens, proceso nuevo) | 7,06–7,23 s **incluye ~0,9 s de carga del modelo por proceso** |
| `llama-server` (ollama) persistente | 1736,7 MB | 87–95 ms/tok (~10,6–11,5 tok/s) | 69–327 ms por request con **`cache_n=39/40`** (prompt repetido cacheado) | 5,65–6,29 s por request (sin carga de modelo) |

Lectura honesta:
- **Memoria:** `qwen-geometric` usa **−43% de RSS** menos (993 vs 1737 MB) en
  esta comparación.
- **Decode puro:** en esta sesión `qwen-geometric` fue ~10–13% más rápido por
  token; el turbo del laptop hace que las diferencias <15–20% no sean
  concluyentes, pero al menos **no hay una brecha de 2×** contra llama.cpp.
- **Prefill:** no es comparable directamente porque llama-server reutilizó
  `cache_n=39/40` del prompt repetido; con prompt nuevo habría que medir su
  prefill real. Nuestro prefill de 40 tokens es ~1,2 s; en REPL nuestro
  prefijo KV reutiliza el header del chat y la caché exacta da 0 ms.
- **Alcance defendible:** “en esta CPU y modelo, con harness de CLI vs server,
  Q4_K_M + tie en `qwen-geometric` logra ~993 MB RSS, decode comparable/levemente
  mejor y prefill ~1,2 s; la ventaja principal es memoria y control, no una
  superioridad de velocidad demostrada”. Para afirmar igualdad de harness hay
  que correr `qwen_geometric --repl-json` persistente vs `llama-server`
  persistente con prompts frescos y el mismo cliente HTTP.

## 3c. Fase 0 Helium — Win grande de RAM: embeddings atados (`QGEO_TIE_EMBED=1`)

Verificado en el GGUF: se cargan por separado `token_embd.weight` (Q4_K,
125,2 MiB) y `output.weight` (Q6_K, 182,6 MiB). En Qwen2.5‑1.5B los pesos
están atados; usar `output.weight` (Q6_K, mayor precisión) como embedding y
no cargar `token_embd` ahorra **~127 MB de RSS sin pérdida** (en realidad
mejora la precisión del embedding).

**Verificación directa del atado** (`benchmarks/resource_profile/tie_probe.cpp`,
2054 filas muestreadas, dequantizando ambos tensores y comparando coseno /
L2 relativa):

| Modelo | cos medio | cos mín | L2 rel media | norm ratio |
|---|---:|---:|---:|---:|
| Q4_K_M (token Q4_K vs output Q6_K) | **0,9972** | **0,9949** | 7,5% | 0,9998 |
| Q3_K_M (token Q3_K vs output Q6_K) | 0,9857 | 0,9766 | 16,8% | 1,0061 |
| Q3_K_S (token Q3_K vs output Q6_K) | 0,9857 | 0,9766 | 16,8% | 1,0061 |

Con coseno ~0,997 en 1536D sobre 2054 filas, los tensores son la misma matriz
de embeddings cuantizada distinto (no pesos independientes); el atado queda
confirmado empíricamente.

Activación por entorno: `QGEO_TIE_EMBED=1` (opt-in; no asumir en modelos
untied). Medición con Q4_K_M, `--chat --ctx 256 -t 0 -n 32`:

| Config | RSS pico real | PPL_base | Salida |
|---|---:|---:|---|
| Q4_K_M normal | 1118,9 MB | 1,5822 | coherente legal |
| **Q4_K_M `QGEO_TIE_EMBED=1`** | **992,2 MB (−126,7 MB, −11,3%)** | 1,5474 | coherente legal |

Con esto Q4_K_M queda a ~57 MB de Q3_K_M pero con 8 hechos más en el
benchmark de 50 hechos — mejor punto calidad/RAM.

También en Fase 0:
- Greedy real con `-t 0` (`temperature=0.0f` en `main`, antes 0.01 esquivaba la
  rama greedy de `sample_token` y hacía `exp`+`partial_sort` de 151.936 logits
  por token).
- `compute_ppl` opt-in (`GenerationConfig`, activado con `-v` o bias): no más
  151.936 `exp(double)` por token cuando no se pide PPL.
- `f16_to_f32` usa `_cvtsh_ss` (F16C) si está disponible.
- `Tensor` default-inicializa `qtype_/layout_/num_elements_` (arregla UB al
  quedar un Tensor default sin asignar, p.ej. `token_embd` no cargado).
- `GGUFLoader::quantization_info` con bounds check (`idx >= NUM_GGML_TYPES`).

## 4. v3.3 implementado — Caché de prefijo KV + n-gram configurable/adaptativo

### 4.1 Caché de prefijo KV (`TokenGenerator`, persistente en `--repl-json`)
- `generate()` ya no hace `reset()` destructivo: llama a
  `reset_generation_state()` y reutiliza el **LCP de tokens** del prompt
  anterior, conservando el KV cache de esas posiciones (la atención es causal;
  el decode solo escribe posiciones posteriores al prompt) y el `hidden_state`
  final del prompt si el LCP es total.
- Campos nuevos en `GenerationStats`: `prefix_reused_tokens`,
  `prefix_total_tokens`; `[prefill]` en `-v` los imprime.
- Verificación (Q4_K_M, `--chat -t 0 -n 32`, REPL con 3 líneas):
  - Prompt 1: 4167,6 ms; mismo prompt repetido: **2985,6 ms** (ahorro ≈1,18 s
    al saltar prefill de ~1,75 s en este CPU).
  - Prompt 2 con prefijo común: 4067,3 ms.
  - **Salidas idénticas byte a byte** a corridas CLI aisladas para los 3 casos
    (lossless / determinista).

### 4.2 Speculative decoding n-gram configurable
- Env nuevos: `QGEO_SPEC_ORDER` (2..6, default 2), `QGEO_SPEC_MAX`
  (1..8, default 3), `QGEO_SPEC_ADAPT=1` (desactiva spec si la aceptación EMA
  cae <25% tras ≥8 drafts). Sigue siendo lossless: verificado hash idéntico
  de salida en todas las configuraciones probadas.
- Prueba en prompt aritmético ("números del 1 al 60 separados por comas"):
  aceptación baja (13,6% con order=2,max=3) y overhead alto; en ese caso el
  modo adaptive corta los drafts temprano (9 drafts vs 125). No conviene
  activarlo por defecto: usarlo solo en cargas repetitivas (código/listas)
  o dejarlo adaptativo.

