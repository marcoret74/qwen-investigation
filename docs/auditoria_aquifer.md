# Auditoría rápida de Aquifer desde la investigación Qwen (18 Dic 2026)

Auditoría en modo lectura + benchmarks locales; **no se modificó `aquifer`**.

## 1. Embeddings atados
- `tools/pack_qwen.py:394-400`: si no hay `lm_head.weight`, empaqueta
  `model.embed_tokens.weight` como lineal (tie manejado, no duplica output).
- `tools/pack_qwen.py:540-545`: además guarda `embed.bf16` crudo (lookup
  exacto) y la copia cuantizada int4 para lm_head → misma matriz en dos
  formatos. En `qwen05_affine`: embed.bf16 260 MB de ~562 MB de artefacto.
- Nuestro `tie_probe` en GGUF Qwen2.5-1.5B: coseno medio 0,9972 entre
  token_embd Q4_K y output Q6_K (misma matriz cuantizada distinto). La
  duplicación bf16+int4 es decisión de calidad; candidata a medir costo/beneficio
  si se quiere reducir tamaño de artefacto.

## 2. Sampler / costos ocultos
- `generate_aquifer.cpp:1146-1160`: tiene rama greedy explícita para
  `g_temperature <= 0`; no se encontró el bug `temp=0.01` de qwen-geometric.
- No se encontró cálculo incondicional de logsumexp/PPL por token.

## 3. Prefill batch B=4 vs B=8 (A/B intercalado, 24 tokens, 4 hilos,
`--mem-policy auto`, warmup, 3-5 rondas; salida hash idéntica)

| Artefacto | B=4 mediana | B=8 mediana | B=8 vs B=4 |
|---|---:|---:|---:|
| qwen05_affine (0.5B) | 218,4 ms | **182,3 ms** | **−16,5%** |
| coder15_affine (1.5B) | 550,9 ms | **542,3 ms** (min 413,6) | **−1,6%** (ruido) |
| qwen3b_affine (3B) | 1041,2 ms | **797,7 ms** | **−23,4%** |

Todos los hashes de salida idénticos entre B=4 y B=8. Conclusión: **B=8 está
bien elegido** en Aquifer; el hallazgo MR=4 de `qwen-geometric` (K-quants Q6_K
con spilling en 19 YMM) no se transfiere a los kernels int4 affine/group32 de
Aquifer.

## 4. Otros resultados transferibles
- Caché semántica `h_0` no apta para auto-hit (16/52 FP en set ampliado):
  respalda el diseño de Aquifer III con catálogo exacto + router + RAG.
- Speculative n-gram: aceptación baja/no acelera en QA general; coincide con la
  corrección de Aquifer² (el +10% con prompt repetido era prompt-lookup).
- Cuantización 3-bit: Q4_K_M 35/50 hechos vs Q3_K_M 28/50, Q3_K_S 23/50;
  respalda descarte de 3-bit en Aquifer.
- Sublayer skipping/early-exit estático training-free colapsa (1 capa FFN ya
  deriva a inglés) — no confundir con la cascada calibrada de Aquifer III.
- Prefetch software por fila en dot loops empeoró −37% en qwen-geometric;
  mantener el esquema de `madvise` por capas del Portero, no mezclar.

## 5. Follow-up 18 Dic: `embed.bf16` vs int4 vs int8 (ver `benchmarks/aquifer_embed_int8/RESULTADOS.md`)
- **int4 como lookup** (eliminar embed.bf16 usando la copia int4 atada):
  empeora PPL +2,5% (1.5B) a +7,2% (0.5B) y deriva en greedy → no conviene.
- **int8 por fila (`embed.i8` + escala fp32/fila)**: PPL indistinguible de bf16
  (≤0,1%), coseno 0,99996, y ahorra **135 MB (0.5B) / 233 MB (1.5B) / 311 MB (3B)**
  (12–23% del artefacto), sin costo de decode medible.
- Recomendación: adoptar `embed.i8` con fallback a `embed.bf16`; prototipo
  validado fuera del repo (no se tocó `aquifer` todavía).

## 6. Implementado en Aquifer (18 Dic 2026)
- `tools/pack_qwen.py`: `--embed-format {i8,bf16,both}` (default **i8**) escribe
  `embed.i8` (int8/fila) + `embed.s8` (escala float32/fila) y registra
  `embed_format` en `manifest.json`; `bf16` queda como legado y `both` para transición.
- `tools/convert_embed_i8.py`: convierte artefactos existentes con `embed.bf16`
  a `embed.i8`+`embed.s8` (atómico; `--keep-bf16` opcional).
- `tools/generate_aquifer.cpp`, `generate_aquifer_diamond.cpp`,
  `generate_qwen.cpp`, `forward_qwen.cpp`: lookup int8 preferente con
  **fallback transparente** a `embed.bf16`; `kv_model_sig` incluye tamaño i8.
- `tools/check_pack.py`: valida `embed.i8`/`embed.s8` o `embed.bf16`.
- Verificado: `make -j4 bins` OK; `make test` suite completa OK; motor nuevo
  con artefacto bf16 y con i8 da hashes de tokens idénticos a los prototipos;
  `generate_aquifer_diamond` también corre con i8; packer i8/bf16/both probado
  con fuente F16 y BF16.
- Nota: `tools/pull.py` sigue listando `embed.bf16` para los artefactos ya
  publicados en el hub; actualizar la lista a `embed.i8`/`embed.s8` cuando se
  republicen los artefactos.

## 7. Follow-up 18 Dic: Diamante contiguo por poda estática — NEGATIVO
(ver `benchmarks/aquifer_diamond/RESULTADOS.md`)
- Se prototipó permutar grupos de 32 neuronas MLP (gate/up filas, down columnas)
  y conservar prefijo contiguo, sin recuantizar. Control 100% reproduce PPL y
  tokens exactos del original.
- **Acelera pero degrada mucho la calidad**:
  - qwen05 90% neuronas: decode **−7,2%** (522,7→485,1 ms/24 pasos) pero PPL
    ES +80,2% / EN +221,8%; incluso 98,7% (podar 2 grupos/capa) ya da ES +4,2%
    y EN +23–45% (energy/random/pca/down similares).
  - coder15 90%: PPL ES +37,4% / EN +181,6%.
- **Descartado Diamante estático training-free**; el techo de velocidad no
  justifica el daño y confirma la advertencia de README/Aquifer².

## 8. Artefactos locales convertidos a `embed.i8` (18 Dic 2026)
- Convertidos con `tools/convert_embed_i8.py` (borrando `embed.bf16`):
  `caudal/build/{coder15,qwen05,qwen15,qwen3b,r1,smol2,tiny}_affine`,
  `aq-models/{qwen05_affine,qwen3b_affine,qwen7b_affine}` y
  `aquifer/models/qwen05_affine`.
- Los pares hardlinkeados `caudal/build` ↔ `aq-models` (qwen05, qwen3b) se
  re-hardlinkearon en `embed.i8`/`embed.s8` para no duplicar.
- Ahorro físico neto: **~1.855 GB** (qwen05 135,5 MB; coder15 232,8; qwen15
  232,8; qwen3b 310,6; r1 232,8; smol2 100,5; tiny 65,4; qwen7b 544,4).
- `tools/pull.py`: descarga `embed.i8`+`embed.s8` si el Hub los tiene; si no,
  cae silenciosamente a `embed.bf16` (compatible con artefactos viejos).
- `tools/probe_projection.py` y `bench/test_{block_selection,diamond_cube,swiglu_diamond}.py`
  actualizados con fallback de lectura i8→bf16.
- Motores y `generate_aquifer_diamond` verificados con artefactos convertidos.

## 9. Publicación al Hub (pendiente de autenticación, 18 Dic 2026)
- Se agregó `aquifer/tools/publish_i8.py`: plan por defecto (dry-run) y subida
  con `--apply` de `embed.i8`, `embed.s8` y `manifest.json` para los 8
  artefactos del registro (`qwen05`, `qwen3b`, `qwen7b`, `qwen15`, `coder15`,
  `r1`, `smol2`, `tiny`), con opción `--delete-bf16` (borrar el `embed.bf16`
  remoto; conservar mientras haya clientes viejos).
- Total a subir: ~1,86 GB (los `weights.bin`/`scales.bin` no cambian).
- **Bloqueado**: `hf auth whoami` → `Not logged in`; `--apply` falla con
  "Token is required" (el Hub además respondió 401 sin auth). No hay token en
  env ni cache. Paso pendiente: `hf auth login` (o `export HF_TOKEN=...` en la
  terminal) y ejecutar `python3 tools/publish_i8.py --apply`.

## 10. Qwen2.5-7B en Aquifer + spec n-gram (18 Dic 2026)
- Medición limpia (sin proceso residual; antes un `chat.py qwen7b` en background
  contaminó las corridas con 4 hilos): 7B `qwen7b_affine` (4,7 GB, embed.i8),
  4 hilos, A/B intercalado, n=8:
  - `--mem-policy auto` (cache caliente): **216 ms/token (4,6 tok/s)**, 18,7 GB/s
    reales, prefill ~0,7 s/11 tok; VmRSS ~4,24 GB.
  - `--mem-policy paged`: **293 ms/tok (3,4 tok/s)**, 17,3 GB/s, prefill ~1,0 s;
    VmRSS ~82 MB.
  - `TIME bytes=3977 MB/token`: piso roofline ~213 ms/tok a 18,7 GB/s → **está
    en el techo del bus**; para acelerar hay que reusar bytes (M>1) o leer menos.
- Spec n-gram (`tools/chat.py` ya usa `--spec 4`; probado con protocolo
  interactivo `--spec {0,4,8}`, 7B, greedy, tokens idénticos en los 3 casos):
  - Prompt repetitivo (lista manzana/pera/uva, 111 tok): 13,32 → **12,02 s**
    (−10%) con spec4 (16/16 propuestas aceptadas; spec8 12,63 s).
  - Pregunta natural corta (17 tok): 3,64 → **3,27 s** (spec4, 1 ronda/2 aceptados).
  - Prompt código repetido (101 tok): 14,92 → 15,09 s (spec4; 1/4 aceptados,
    apenas +1% overhead). Sin cambios de salida.
- Conclusión: spec n-gram es lossless y ayuda cuando hay repetición en el
  contexto (el prefill de prompts largos domina el wall); no resuelve el techo
  de banda en texto general. Siguiente candidato: draft 0.5B + verificación
  batcheada del 7B.
- `tools/chat.py`: `qwen7b` agregado a `--model`; búsqueda de artefacto en
  `aq-models`; `tokenizer.json` copiado a `aq-models/qwen7b_affine`.

## 11. Draft 0.5B + verificación batcheada sobre 7B (18 Dic 2026)
- Prototipo (copia temp del engine actual con i8 + protocolo de `exp/draft-spec`)
  y scripts en `benchmarks/aquifer_draft/`.
- **Funciona y acelera, lossless**: target 7B solo vs draft 0.5B (`k=4`):
  - natural: 5,14 → 6,20 tok/s (+20,6%), aceptación 56%.
  - teorema 32 tok: 4,24 → 6,99 tok/s (+65%), aceptación 58% (k2 +28%,
    k6 +53%, k8 +25%).
  - código 24 tok: 4,61 → 7,28 tok/s (+58%), aceptación 58%.
  - código 32 tok: 4,53 → 5,49 tok/s (+21%) (k6/k8 ya no ganan).
- k=4 óptimo; tokens idénticos al target solo (hasta n; pueden sobrar tokens
  de la cola de un lote aceptado). Invierte el resultado negativo previo en
  1.5B/3B: con target 7B a 216 ms/tok, el draft ~20 ms/tok sí se amortiza.
- Pendiente sugerido: integrar `--draft ART --spec-k 4` en engine/chat y medir
  RSS total de ambos modelos (0.5B+7B ≈ 4,7 GB residentes en esta máquina).

## 12. Decoding draft integrado opt-in en Aquifer (18 Dic 2026)
- `tools/generate_aquifer.cpp`: agregado protocolo interactivo
  `BEGIN / NEXT / DRAFT / VERIFY / COMMIT / SYNC` (portado de `exp/draft-spec`
  sobre el engine actual con embed.i8; no cambia el comportamiento por defecto).
- `tools/draft_proxy.py`: proxy de protocolo que lanza target + draft y hace
  verificación batcheada greedy (k configurable, default 4). Fallback a PROMPT
  normal del target si temperature>0 o repeat_penalty>1. Hijos mueren con el
  proxy (`PR_SET_PDEATHSIG`).
- `tools/chat.py`: nuevos flags `--draft qwen05` (clave de modelo o ruta de
  artefacto) y `--draft-k 4`. Con `--draft`, chat.py lanza `draft_proxy.py`
  en vez del motor directo; el resto de la interfaz interactiva se mantiene.
- Verificado en vivo:
  `python3 tools/chat.py --model qwen7b --draft qwen05 --n 32`
  → respuesta coherente de 32 tokens a **4.7 tok/s** (incluyendo overhead de
  chat; antes ~2.8-4.6 tok/s según prompt) y sin procesos huérfanos.
- Prototipo y benchmarks previos en `benchmarks/aquifer_draft/`.

## 13. Draft en sesión multi-turno y A/B aislado (18 Dic 2026)
- Benchmark multi-turno (system + historial creciente, 4 turnos, n=32,
  `benchmarks/aquifer_draft/session_bench.py`):
  - Target 7B solo: 3,04 / 3,30 / 3,18 / 3,21 tok/s.
  - Draft 0.5B (authored via proxy, k=4): 2,77 / 3,77 / 2,61 / 2,89 tok/s;
    aceptación 39% / 52% / 25% / 52%.
  - TTFT del proxy ~1s mayor (prefill del draft + verificación); con
    aceptación baja (25%) el draft pierde; con 52% gana ~+14%. La ganancia
    depende de la aceptación del prompt/contexto y del throttling térmico
    (sostenido baja de 4,6 a ~3 tok/s en esta notebook de 15 W).
- A/B aislado con cooldown (mismo prompt, hash idéntico target vs draft,
  `benchmarks/aquifer_draft/ab_session.py`):
  - target: 2,90 / 2,81 / 2,84 tok/s
  - draft : 3,12 / 3,17 / 3,06 tok/s (~+8-10%), tokens idénticos.
- Conclusión: integración correcta y lossless también en multi-turno, pero
  el beneficio neto depende de la aceptación; candidato siguiente: k adaptativo
  (bajar a k=2/desactivar draft si la aceptación reciente es baja) y/o mejorar
  la alineación del draft con el template de chat; el overhead de IPC del proxy
  no es el cuello (ms vs segundos).

## 14. K adaptativo en multi-turno — resultado honesto (18 Dic 2026)
- `draft_proxy.py`: k adaptativo por aceptación (ventana corta: avg accepted/round;
  <1.7 baja a k=2; <1.2 apaga draft el resto del turno). Flag `--no-adaptive`.
- Re-bench multi-turno (mismo harness, 4 turnos, n=32, system+historial):
  target solo: 3,02 / 3,25 / 3,18 / 3,08 tok/s (total 40,9 s).
  draft adaptativo: 2,94 / 3,61 / 2,84 / 2,94 tok/s (total 41,9 s).
  Solo el turno 2 ganó (+11%); 1, 3 y 4 quedaron ~0-5% más lentos.
  En turno 3 el adaptativo redujo propuestas (9/22 vs 21/84 antes) pero aun así
  perdió; el TTFT del proxy fue 1-3 s mayor que target solo en cada turno.
- Conclusión: el draft 0.5B da ganancias claras en prompts aislados con
  aceptación alta (50-58%), pero en chat multi-turno el overhead de prefill/
  sincronización del draft y la aceptación variable lo dejan ~break-even.
  Antes de recomendarlo en chat: reducir TTFT del proxy (sincronizar mejor el
  prefix cache de ambos motores y no re-prefillar el draft) o usarlo solo en
  respuestas largas/turnos únicos.

## 15. Intento de kernel affine M=8 sin spill — NEGATIVO (18 Dic 2026)
- Se probó separar el término de mínimos a un pase corto y procesar bloques de
  a 2 (4 grupos) para liberar los 8 YMM de `minacc[8]`.
- Correctitud: `test_affine_g32` OK (M=1/3/4, err≤7.6e-5) y 7B prefill 130 tok
  produjo tokens idénticos al binario viejo en 4 rondas.
- Rendimiento: **sin mejora**; microbench aislado `N=8192,K=3584,M=8`:
  viejo mediana 5.16 ms vs nuevo 5.37 ms (~4% más lento); engine prefill 130 tok
  mediana vieja 9187 ms vs nueva 9120 ms (ruido térmico, ~0.7%).
- Conclusión: el prefill de Aquifer no está limitado por spills de `minacc`;
  el kernel M>1 es cómodo en computo/x-cargas (microbench ~3.5 GB/s efectivo).
  Se **revirtió** el header a la versión original; suite en verde.
  Para acelerar prefill haría falta un microkernel GEMM con tiling de filas
  N (reusar x en registros para varias filas) u otra estrategia, no este cambio.

## 16. Microbench de tiling N para prefill (18 Dic 2026)
- `bench_tile.cpp`: N=8192, K=3584, dos tandas M=8 (equivale a B=16),
  sin tocar el kernel; sólo se parte N en tiles y se reusan las filas de
  pesos en L2 entre las dos tandas de tokens.
- Resultado (mediana de 5): sin tile 10,68 ms (3,44 GB/s efectivos);
  tile 64: **8,79 ms (4,18 GB/s, −17,7%)**; tile 128: 9,13 ms; tile 256:
  9,50 ms; tile 512: 9,59 ms. y0/y1 idénticos.
- Conclusión: el tiling de filas da ~18% de mejora, pero sólo si el motor
  procesa B=16 tokens por pasada (hoy kMaxM=8 para kernels/atención/buffers).
  Integrarlo exige duplicar buffers de activación/logits y atención m=16;
  ganancia esperada en TTFT del 7B: ~0,4 s por turno de 40 tokens nuevos.
  No integrado aún; el headroom grande del prefill (~8 vs 18 GB/s) sigue en
  el microkernel/estructura, no en un simple reordenamiento.

## 17. Prefill B=16 con tiling de filas N=64 — integrado (18 Dic 2026)
- `tools/generate_aquifer.cpp`:
  - `kMaxPrefill=16` (se mantiene `kMaxM=8` para decode/kernels/spec).
  - Buffers de activación/logits dimensionados a 16 tokens solo para prefill.
  - `gemv_group_M` con M>8: divide tokens en dos tandas M=8 y recorre las
    filas asignadas en tiles de 64, reusando pesos/escalas en L2 entre ambas
    tandas (kernel M<=8 sin cambios; decode no regresa).
  - Default `--prefill-batch 16` (rango 1..16) en engine y `tools/chat.py`.
- Correctitud (salida greedy idéntica B=8 vs B=16):
  - qwen7b 130 tok: 4/4 corridas `SEQ0` idéntico.
  - qwen05 y coder15 130 tok: idénticos.
  - `make test`: suite completa en verde.
- Prefill medido (4 hilos, `auto`, 130 tokens, A/B intercalado):
  - qwen7b: B=8 mediana 10.378 ms vs **B=16 9.321 ms (−10,2%)**.
  - qwen05: 807 ms → **689 ms (−14,6%)**.
  - coder15: 2.661 ms → **1.957 ms (−26%, con ruido térmico)**.
- Chat: `chat.py --model qwen7b --draft qwen05 --n 32` sigue funcionando
  (4,5 tok/s en la corrida de humo; respuesta idéntica).

## 18. Calidad de fóvea dinámica (Diamante real) — NEGATIVO (18 Dic 2026)
- `benchmarks/aquifer_fovea_quality/ppl_fovea.py`: oráculo PyTorch de
  `qwen05_affine` + `diamond.bin` real, máscara top-k por token/capa según
  `r=norm((h-w_mean)@V3.T)`, score `r@p3.T`, sobre `silu(gate)*up`.
- PPL ES 512 tok (baseline 37,364): ratio 90% → 73,624 (+97%); 75% → 283,19
  (+658%); 50% → 16.475 (+43.994%).
- **La fóvea dinámica tampoco aguanta calidad**; no vale la pena el kernel de
  bloques contiguos. Cierra fóvea/Diamante training-free en qwen05 (junto a
  poda estática). Siguiente línea abierta sin caché: low-rank calibrado/SVD
  o distilación; no fovea.

## 19. Low-rank MLP por SVD plano — NEGATIVO (18 Dic 2026)
- `benchmarks/aquifer_lowrank/ppl_lowrank.py`: factoriza gate/up/down de
  `qwen05_affine` vía eig de Gram; control r=896 reproduce PPL 37,3643 exacto.
- r=880 (sólo 1,8% dims descartadas) → PPL 202,6 (+442%); r=800 → 14.669;
  r=768 → 23.908; r=512 → 317.804; r=384 → 6,8M. El espectro MLP es casi plano
  y el error se compone en 24 capas × 3 matrices.
- Conclusión: low-rank training-free **no es viable**; sólo tendría chance con
  calibración de activaciones/canales sparse (R-Sparse/ASVD/SVD-LLM) o
  fine-tuning/destilación. No se tocó el motor.

## 20. ASVD (SVD ponderado por activaciones RMS) — mejor pero NEGATIVO (18 Dic)
- `benchmarks/aquifer_asvd/ppl_asvd.py`: calibración RMS por canal, W_eff=W·diag(s),
  Gram eig, factores float32; baseline 37,3643.
- r=768: PPL 86,69 (+132%) [vs SVD plano 23.908]; r=640: 357,9; r=512: 5.266;
  r=384: 58.586. Ahorro real sólo con r<757 y ahí explota.
- Mejora cualitativa vs SVD plano pero sigue lejos de ser utilizable;
  haría falta sparse exacto + low-rank del residuo (R-Sparse) y/o recuperación
  con fine-tuning. No se tocó el motor.

## 21. R-Sparse híbrido (sparse exacto + low-rank residual) — NEGATIVO en 0.5B
- `benchmarks/aquifer_rsparse/ppl_rsparse.py` (+ variante): canales exactos S%
  por RMS + SVD ponderado del residual r; baseline 37,3643.
- Curva: S90/r64 → 95,5% bytes, PPL 38,69 (+3,6%); S80/r128 → 91,6% bytes,
  44,40 (+18,8%); S70/r192 → 88,5% bytes, 50,48 (+35,1%); S50/r192 → 70,5%
  bytes, 221 (+492%). Mejor que ASVD puro pero ROI pésimo en qwen05.
- Conclusión: compression training-free con esta receta no rinde en 0.5B
  cuantizado; requeriría optimización fina por capa + recuperación/entrenamiento.

## 22. R-Sparse selectivo por sensibilidad de capa (18 Dic)
- Sensibilidad de cada capa (S50/r192 aplicado a una sola capa): L00 +23,5%,
  L23 +47,6% PPL; capas medias ~+0,1–3% (L20 +0,1%, L12 +0,4%, L16 +0,5%,
  L14 +0,7%, L01 +1,0%). Extremos sensibles, centro tolerante.
- Comprimiendo solo capas tolerantes: 4 capas → PPL +1,0% con ~96,9% bytes
  (~−3,1%); 8 capas → +17,1% (-6,3%); 12 → +32,1% (-9,4%).
- ROI chico para la complejidad (kernel sparse+lowrank): −3% bytes por +1% PPL;
  no supera a embed.i8. Se cierra la línea compresión training-free.

## 23. Línea base para destilación de dominio — gap 7B vs chicos (18 Dic)
- Antes de entrenar (inviable en esta notebook: sin GPU/CUDA, 4 hilos CPU,
  10 GiB RAM) se midió el gap de calidad con 50 capitales (mismo set/estricto
  y alias, plantilla chat, greedy, 8 tokens):
  - qwen05 16/50 estricta, 22 alias, p50 265 ms.
  - qwen15 previo Q4_K_M 35/50, 38 alias.
  - qwen3b 38/50, 41 alias, p50 1.636 ms (84,8 s total).
  - qwen7b 41/50, 44 alias, p50 3.582 ms (188,7 s total).
- 7B gana +6/+6 sobre 1.5B y +3/+3 sobre 3B pero a ~2,2× latencia del 3B;
  0.5B muy lejos (16/50). Destilar 7B→1.5B/3B tiene sentido de calidad pero
  requiere GPU/entrenamiento; en CPU no es viable en esta sesión. Scripts y
  JSON en `benchmarks/aquifer_distill/`.

## 24. Factibilidad LoRA CPU 0.5B (18 Dic)
- `benchmarks/aquifer_distill/lora_cpu/train_lora_feas.py`:
  - base qwen05_affine dequantizada float32, LoRA r=2 en gate/up/down
    (24 capas, 829.440 params, 3,3 MB), datos: 40 respuestas del 7B a 50
    capitales, holdout 10, chat template, loss en tokens de respuesta.
  - 3 épocas, 4 hilos CPU: train loss 0,63→0,26→0,10; holdout CE 1,666→0,543;
    total 120 s (~0,75 s/paso). Pipeline viable para juguetes cortos; no
    prueba calidad real, no es destilación de dominio, y el motor no carga LoRA.

## 25. LoRA 0.5B fusionado + evaluación (18 Dic) — factibilidad, calidad NEGATIVA
- `benchmarks/aquifer_distill/lora_cpu/fuse_lora_artifact.py`: fusiona
  W += (B@A)/2 en 72 matrices MLP y re-cuantiza affine (err ~0.003); artefacto
  temporal 426 MB en `/tmp/opencode/aquifer_lora/art_qwen05_lora`.
- Capitales 50: base 16/50 estricta (22 alias) → LoRA 17/50 (23 alias); sólo
  cambió Noruega (correcto). Pero en prompt general de C++: base coherente;
  LoRA colapsa a "Um, um, um, ...".
- Pipeline CPU (entrenar→fusionar→evaluar) validado; el adaptador mínimo
  sobreajusta y degrada capacidad general. No se reemplazó el artefacto
  canónico ni se tocó el motor.

## 26. LoRA 0.5B con replay de texto general (18 Dic) — colapso evitado
- `benchmarks/aquifer_distill/lora_cpu/train_lora_mix.py` (r=2, lr=2e-4,
  40 QA + 32 ventanas corpus_es, 2 épocas, 110 s CPU):
  - holdout QA CE 1,666→0,467; texto general holdout 5,358→4,679.
  - Artefacto fusionado `art_qwen05_lora_mix`: capitales 16/50→17/50 estricta
    (22→23 alias; Noruega Oslo correcto); prompt general C++ **coherente igual
    que base** (no colapso). Pipeline CPU validado; +1/50 no es mejora real.
