# Plan de eficiencia CPU para `qwen-geometric` (Qwen2.5-1.5B-Instruct, i7-10510U)

> [!IMPORTANT]
> Este plan fue redactado en modo solo lectura (sin editar repositorios ni ejecutar comandos). Todas las afirmaciones de código citan líneas reales verificadas en `qwen-geometric`; las ganancias estimadas están marcadas explícitamente como **estimación** y deben validarse con el protocolo de medición incluido.

## Objetivo

Reducir de punta a punta **RAM (RSS)**, **latencia (prefill + decode)** y **energía (J/token)** corriendo Qwen2.5-1.5B-Instruct en Intel Core i7-10510U (4C/8T, L1d 32 KB, L2 256 KB, L3 8 MB, AVX2+FMA+F16C, sin AVX-512/VNNI, 8 GB RAM, sin GPU), manteniendo calidad óptima y sin introducir regresiones de exactitud.

---

## Diagnóstico verificado en código (hallazgos clave)

1. **Prefill FFN (`batch_ffn_ms` = 1656 ms, 86% del prefill ~40 tok) está severamente limitado por cómputo/registros, no por ancho de banda DRAM:**
   - Roofline para Qwen2.5-1.5B FFN (`28` capas, `H=1536`, `inter=8960`, `M=40`):
     - Lectura de pesos FFN (1 pasada): ~750 MB → a 13.6–17.25 GB/s medidos (`v2.0`) son **43–55 ms**.
     - Cómputo FFN (`28 × 3 × 8960 × 1536 × 40` MACs): **46.3 GMACs** → en 1656 ms son **~28 GMAC/s** (~7–15% del pico teórico INT8 de 4 núcleos Skylake/Comet Lake).
   - Causas directas en [dequantizer.cpp](file:///home/marco/source/repos/qwen-analisis/qwen-geometric/src/ports/dequantizer.cpp):
     - `dot_q6_k_q8_m<8>` (L1053–1130) mantiene vivos `acc[8] + qv[4] + sv[4] + m4 + m3 + ones` = **19 registros YMM en un CPU de 16 YMM**, antes de los temporales `xv/prod/mul/cvtepi32_ps`. Esto provoca *register spilling* severo en `ffn_down` (`Q6_K`, ~42% de bytes FFN).
     - `dot_q4_k_q8_m<8>` (L990–1050) usa `acc[8] + m4 + ones + v + lo + hi` = **13 YMM** antes de `xlo, xhi, s1, s2, cvtepi32_ps, set1_ps` → también derrama a stack.
     - Ambos kernels convierten `int32 → float`, multiplican escalas y aplican `bsums` **8 veces por super-bloque (256 pesos)** dentro del loop de `m`, cuando acumular en `int32` por super-bloque **no puede desbordar** (máx. `Q4_K` ≈ `30.7M`, `Q6_K` ≈ `32.5M` vs `INT32_MAX = 2.14B`) y permite 1 sola conversión a `float` por super-bloque.
     - `dot_rows_q8` (L1174–1220) itera `r` afuera y `m += 8` adentro: para `M=40` **desempaca cada fila 5 veces**; en `ffn_down` (`in_dim=8960`), 8 activaciones (`xq+xd+bsums`) ocupan ~90 KB (> L1d 32 KB), y 40 ocupan ~452 KB (> L2 256 KB). Con 8 hilos HT (2/núcleo), L1d/L2 efectivo se reduce a la mitad — explica por qué `threads=4` (1666 ms) superó a `threads=8` (1919 ms).
     - `f16_to_f32` (L49–76) es escalar con branches en vez de `_cvtsh_ss` (`__F16C__`, que ya se usa en `dequantize_f16` L202).
   - Causas directas en [generate_tokens.cpp](file:///home/marco/source/repos/qwen-analisis/qwen-geometric/src/application/generate_tokens.cpp):
     - `matmul_batch` (L487–500) hace `Y.assign(M * out_dim, 0.0f)` (zero-fill innecesario: ~87 MB de escrituras por prefill en FFN) y cuantiza `b_norm_` en 1 solo hilo **3 veces en atención** (Q/K/V, L539–541) y **2 veces en FFN** (gate/up, L625–626).
     - SwiGLU (L629–633) corre `std::exp` escalar en 1 solo hilo (`28 × 40 × 8960 = 10M` llamadas).
     - Nota de medición: en [generate_tokens.hpp](file:///home/marco/source/repos/qwen-analisis/qwen-geometric/include/qwgeo/application/generate_tokens.hpp#L50) el comentario dice "proyección O + FFN", pero `t_ffn_book` (L617) está *después* de `attn_o` (L614), así que `batch_ffn_ms` sí mide solo FFN (~44 ms faltantes = `attn_o` + embeddings + overhead).

2. **Ganancias lossless inmediatas en decode y RAM encontradas en el código:**
   - **Bug de camino greedy en [main.cpp](file:///home/marco/source/repos/qwen-analisis/qwen-geometric/src/main.cpp#L221-L222)**: `--temp 0` fija `cfg.temperature = 0.01f`, que **no entra** en `if (temperature < 1e-5f)` de `sample_token` ([generate_tokens.cpp](file:///home/marco/source/repos/qwen-analisis/qwen-geometric/src/application/generate_tokens.cpp#L685)). En modo greedy el CLI alloca ~1.8 MB (`scaled` + `indices`), ejecuta 151.936 `std::exp(float)` y un `std::partial_sort` por token.
   - **`logprob_under` incondicional** ([generate_tokens.cpp](file:///home/marco/source/repos/qwen-analisis/qwen-geometric/src/application/generate_tokens.cpp#L1087-L1095)): ejecuta 151.936 `std::exp(double)` por cada token generado aunque no se pase `--verbose` ni `--bias-domain`.
   - **Posible duplicación `token_embd` / `output` (~125 MiB RSS)**: Qwen2.5-1.5B-Instruct oficial tiene `tie_word_embeddings: true`. En [test_qdot.cpp](file:///home/marco/source/repos/qwen-analisis/qwen-geometric/src/test_qdot.cpp#L68-L73) se ve que el GGUF del proyecto carga `token_embd` (`Q4_K`, ~125 MiB) y `output` (`Q6_K`, ~183 MiB) por separado (coherente con 1060 MiB vs ~941 MiB de Q4_K_M estándar). **Hipótesis a verificar** comparando filas dequantizadas de ambos tensores: si derivan del mismo tensor atado, reutilizar `output` para embeddings ahorraría ~125 MiB de RSS sin pérdida de calidad (de hecho Q6_K > Q4_K).
   - **Bug latente en [gguf_loader.cpp](file:///home/marco/source/repos/qwen-analisis/qwen-geometric/src/infrastructure/gguf_loader.cpp#L15-L39)**: `NUM_GGML_TYPES = 18` sin *bounds check* al indexar `quantization_table`, y el índice 15 está etiquetado `IQ4_XS` (en GGML real, `IQ4_XS` es 23 y 15 es `Q8_K`).
   - **`ThreadPool::parallel_for`** ([thread_pool.hpp](file:///home/marco/source/repos/qwen-analisis/qwen-geometric/include/qwgeo/infrastructure/thread_pool.hpp#L50-L80)): ~113 barreras mutex+CV por token de decode.
   - **`Q3_K` sin kernel batcheado**: `dot_rows_q8` (L1146, L1224–1232) solo vectoriza en lote `Q4_K` y `Q6_K`; `Q3_K` cae a `M` llamadas virtuales a `dot_quantized`, desempacando `hmask/qs/aux` `M` veces por fila.

---

## Fases de implementación propuestas

### Fase 0 — Baseline calibrado y micro-fixes sin riesgo (1–2 horas)

#### 0.1 Oracle de hardware (sin cambios de código)
Correr en la misma i7-10510U con governor fijo y RAPL:
- `llama-bench` (si está instalado) sobre el mismo `Q4_K_M` (`-p 40 -n 64 -t 4`), para fijar el techo real del hardware en prefill y decode.
- Combinar los flags ya existentes: `QGEO_THREADS=4 QGEO_PREFILL_BATCH=64` (y probar `96`) vs baseline, en rondas intercaladas.
- Verificar si `token_embd` y `output` están atados en el GGUF actual (comparar coseno / max|diff| de 16 filas dequantizadas).
- Instrumentar sub-timers en `forward_layer_batch` (`norm`, `quant`, `gate+up`, `swiglu`, `down`, `attn_o`).

#### 0.2 Fixes lossless de bajo riesgo
- [main.cpp](file:///home/marco/source/repos/qwen-analisis/qwen-geometric/src/main.cpp#L221-L222) y [generate_tokens.cpp](file:///home/marco/source/repos/qwen-analisis/qwen-geometric/src/application/generate_tokens.cpp#L685):
  ```cpp
  // main.cpp
  cfg.temperature = (temp > 0.0f) ? temp : 0.0f;
  // generate_tokens.cpp (sample_token)
  if (temperature < 1e-5f || top_p <= 0.0f) { /* argmax fast-path */ }
  ```
- [generate_tokens.cpp](file:///home/marco/source/repos/qwen-analisis/qwen-geometric/src/application/generate_tokens.cpp#L1122-L1128): calcular `logprob_under` solo cuando `config.compute_logprobs` sea `true` (`verbose || bias_policy`).
- [generate_tokens.cpp](file:///home/marco/source/repos/qwen-analisis/qwen-geometric/src/application/generate_tokens.cpp#L77): default de `num_threads_` a núcleos físicos (o `min(hw/2, 4)` si SMT detectado, con override `QGEO_THREADS`) y `prefill_batch = 64` en [generate_tokens.hpp](file:///home/marco/source/repos/qwen-analisis/qwen-geometric/include/qwgeo/application/generate_tokens.hpp#L36).
- [dequantizer.cpp](file:///home/marco/source/repos/qwen-analisis/qwen-geometric/src/ports/dequantizer.cpp#L49-L76): usar `_cvtsh_ss(h)` bajo `#if defined(__F16C__)`.
- [gguf_loader.cpp](file:///home/marco/source/repos/qwen-analisis/qwen-geometric/src/infrastructure/gguf_loader.cpp#L38-L44): agregar *bounds check* sobre `quantization_table` y corregir comentario/etiqueta de índice 15.

---

### Fase 1 — Prefill FFN y fusión de `forward_layer_batch` (sin repack de pesos, cero RAM extra)

#### 1.1 [MODIFY] [generate_tokens.cpp](file:///home/marco/source/repos/qwen-analisis/qwen-geometric/src/application/generate_tokens.cpp)
- Eliminar `Y.assign(M * out_dim, 0.0f)` en `matmul_batch` → usar `Y.resize(M * out_dim)` (ya que `dot_rows_q8` sobrescribe cada salida).
- Agregar helper `quantize_act_batch(X, M, in_dim)` (paralelizable por token `m` en `pool_` cuando `M * in_dim >= 32768`).
- En `forward_layer_batch`:
  - **Atención**: cuantizar `b_norm_` **una sola vez**, y fusionar Q, K, V en un único `parallel_for` (igual que `forward_attention` L297–315).
  - **FFN**: cuantizar `b_norm_` **una sola vez**, fusionar `ffn_gate` + `ffn_up` + `SwiGLU` en un único `parallel_for` sobre `inter` (igual que `forward_ffn` L412–422, evitando escribir `b_gate_` / `b_up_` a DRAM y re-leerlos después!).
  - Para `SwiGLU`, mantener `std::exp` por defecto (o `fast_exp` opt-in con `QGEO_FAST_EXP=1` si `test_batch` y KL lo aprueban).

#### 1.2 [MODIFY] [dequantizer.cpp](file:///home/marco/source/repos/qwen-analisis/qwen-geometric/src/ports/dequantizer.cpp)
Reemplazar el path `M=8` con *spilling* por **acumulación `int32` por super-bloque + tile `MR=4` + scratchpad L1d**:

**Paso 1.2a (mínimo cambio, prueba inmediata):**
- En `dot_q4_k_q8_m<M>` y `dot_q6_k_q8_m<M>`:
  - Despachar `MR = 4` (en vez de `8`, especialmente crítico en `Q6_K`) para eliminar spills en 16 YMM.
  - Acumular `blk_i32[m]` y `corr_i32[m]` en enteros dentro del super-bloque `b`, y hacer **1 sola** conversión `_mm256_cvtepi32_ps` + `fmadd` al final de cada bloque `b` (en vez de 8).
  - Para `Q6_K`, no mantener `qv[4]` y `sv[4]` simultáneamente vivos en registros; desempaquetar 1 grupo `s` a la vez (o a `alignas(32) uint8_t q_tmp[256]`).

**Paso 1.2b (layout block-major de activaciones para `M > 8`, **sin** cambiar el layout de pesos):**
- Cuando `M > 8`, reordenar activaciones a `xq_blk[nb][M][256]`, `xd_blk[nb][M]`, `bs_blk[nb][M][16]`.
  - Para `M = 40`: `1` super-bloque de activaciones pesa `40 × 256 B + 160 B + 2560 B` ≈ **12.7 KB** → **100% residente en L1d (32 KB)**.
- Procesar filas en `ROWS_CHUNK = 16` (`acc_chunk[16][M]` ≈ `2.56 KB` en L1d):
  ```cpp
  // Pseudocódigo del núcleo block-outer (orden b=0..nb-1 preservado -> exactitud numérica)
  for (std::size_t r0 = 0; r0 < nrows; r0 += RCHUNK) {
      const std::size_t rn = std::min(RCHUNK, nrows - r0);
      alignas(32) float acc[RCHUNK][MAX_M] = {}; // o slice de tamaño rn*M en L1d
      for (std::size_t b = 0; b < nb; ++b) {
          const int8_t* xqb = xq_blk + b * M * 256;
          const float*  xdb = xd_blk + b * M;
          const int32_t* bsb = bs_blk + b * M * 16;
          for (std::size_t dr = 0; dr < rn; ++dr) {
              const uint8_t* blk = base + (r0 + dr) * row_bytes + b * block_bytes;
              // 1) Desempacar blk UNA sola vez a scratchpad L1d (q_tmp[256], sc[], mins[])
              // 2) Barrer m = 0..M en grupos de MR=4 (int32 dentro del super-bloque)
              // 3) Al final del bloque: acc[dr][m] += d*xd*float(blk_i32) - dmin*xd*float(corr_i32)
          }
      }
      // Escribir acc[dr][m] -> out[m * out_stride + r0 + dr]
  }
  ```
- **Estimación (no medida):** combinando Fase 0 + 1.1 + 1.2a + 1.2b, el prefill ~40 tok en `Q4_K_M` debería bajar de **1919 ms** a **~450–850 ms** (2.2–4× más rápido), acercándose al rango del roofline de cómputo en i7-10510U.

---

### Fase 2 — Deduplicación `token_embd`/`output` y evaluación honesta de cuantización

#### 2.1 [CONDICIONAL] Deduplicar `token_embd` y `output` ([load_model.cpp](file:///home/marco/source/repos/qwen-analisis/qwen-geometric/src/application/load_model.cpp#L157-L160))
- Solo si la verificación de Fase 0 confirma que derivan del mismo tensor atado en Qwen2.5-1.5B-Instruct: usar `output` (`Q6_K`) para embeddings y no retener `token_embd` (`Q4_K`). Ahorro esperado: **~125 MiB RSS** (11% de la RAM total).

#### 2.2 Kernel batcheado AVX2 para `Q3_K` ([dequantizer.cpp](file:///home/marco/source/repos/qwen-analisis/qwen-geometric/src/ports/dequantizer.cpp#L860-L907))
- Obligatorio **antes** de comparar tiempos de prefill entre `Q3_K_S` / `Q3_K_M` y `Q4_K_M`.
- Usar el mismo patrón `block-outer` con `q_tmp[256]` (desempacar `hmask`/`qs`/`aux` una vez por super-bloque y barrer `M` con `MR=4` y acumulación `int32`).

#### 2.3 Protocolo honesto de decisión `Q3_K_S` vs `Q3_K_M` vs `Q4_K_M` (+ `imatrix`)
1. Generar `Q4_K_M + imatrix`, `Q3_K_M + imatrix` y `Q3_K_S + imatrix` usando `llama-imatrix` con un corpus de calibración representativo y **disjunto** del set de evaluación (mezcla ES + EN + código + instrucciones, ~512–1024 chunks).
2. Métricas mínimas (todas contra referencia **`F16` o `Q8_0`**, nunca contra `Q4_K_M`):
   - **PPL corpus** fijo (ej. WikiText-2 test + corpus ES/instrucciones, 2k–8k tokens, ventana 256–512).
   - **Divergencia KL forward** `D_KL(P_ref || P_q)`: media, p95 y p99 sobre 1k–2k tokens + **top-1 agreement %** y **top-5 overlap**.
   - **Set factual/instruccional ampliado**: ≥150–200 ítems greedy (`-t 0`), reportando **McNemar pareado** (regresiones vs mejoras ítem por ítem), ya que con `n=50` el error estándar es ~6.5 pp (±3.2 hechos a 1σ).
   - **Eficiencia real**: RSS pico (`/usr/bin/time -v`), prefill ms (con kernel `Q3_K` batcheado listo), decode ms/tok sostenido (rondas intercaladas, governor fijo), **latencia por hecho correcto** (`ms_total / accuracy`) y **J/token** via Intel RAPL.

---

### Fase 3 (Opcional, solo si la brecha con `llama-bench` lo justifica)
- **Repacking de pesos en carga (`Q4_K_4x8` / `Q6_K_4x8` intercalado)** para eliminar overhead de unpacking en el loop interno (sin RAM extra si es in-place).
- **KV cache F16** (solo si se despliega con `--ctx >= 2048`; a `--ctx 256` solo pesa 14 MiB).
- **`IQ4_XS` / `IQ3_S` con `imatrix`** solo si existe un límite duro de RSS < 950 MB que `Q4_K_M` deduplicado no cumpla (requiere implementar parser + dequant + kernel AVX2 para tipos GGML `>= 18`).

---

## Plan de verificación

### Tests automatizados
```bash
./build.sh --test
```
Deben pasar los 8 tests (`test_quant`, `test_qdot`, `test_tok`, `test_cmp`, `test_batch` con `maxdiff < 1e-3`, `test_context`, `test_gguf`, `test_full_load`), además de correr con `QGEO_MODEL` apuntando a un GGUF `Q3_K_M` / `Q3_K_S` al agregar el kernel batcheado `Q3_K` (verificar `M=1`, `M=4`, `M=32`, `M=40` vs referencia `dot_quantized`).

### Verificación manual / benchmarks
- Comparar **antes/después** en rondas intercaladas (mínimo 5 rondas, mediana y rango) con governor fijo y registro de frecuencia/RAPL (`/sys/class/powercap/intel-rapl/intel-rapl:0/energy_uj`):
  - Prompt chat ~40 tok (`--ctx 256`, `-t 0`, `-n 64`) y prompt largo ~256 tok.
  - Desglose `[batch]`, `[prefill]`, `[decode]`, `[logits]`, `[total]`, y RSS pico via `/usr/bin/time -v`.
  - Confirmar salida token-a-token idéntica en greedy antes y después de Fase 0/1 (o diferencia de logits `< 1e-3` si cambia orden de reducción de `int32` → `float`).
