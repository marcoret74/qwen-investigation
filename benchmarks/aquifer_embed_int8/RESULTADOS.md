# Aquifer — experimento `embed.bf16` vs embedding int4 vs int8 (18 Dic 2026)

Prototipo **fuera de `aquifer`** (copia del engine y artefactos en `/tmp/opencode`);
no se modificó el repo. Objetivo: ver si se puede eliminar la duplicación
`embed.bf16` (lookup) + copia int4 affine de `embed_tokens` (lm_head atado)
sin perder calidad, reduciendo tamaño de artefacto.

## Qué se probó
- **int4 (estado actual del lineal atado)**: lookup de embeddings dequantizando
  la copia int4 affine group32 ya presente en `weights.bin`/`scales.bin`
  (elimina `embed.bf16` por completo).
- **int8 por fila**: `embed.i8` (int8 simétrico, escala fp32 por fila en
  `embed.s8`, 0,6 MB extra) + lookup `q * scale` en el engine.
- Referencia: `embed.bf16` crudo (lookup actual).

Error de reconstrucción del embedding (200–500 filas muestreadas):
- int4 affine: coseno medio **0,99686** (mín 0,99626), error rel. norma +0,38%.
- int8/fila: coseno medio **0,999958** (mín 0,99983), error rel. norma +0,007%.

## Perplejidad (PPL, ventana 512 tokens, oráculo PyTorch con pesos del artefacto)
| Modelo | Corpus | bf16 | int8 | int4 |
|---|---|---:|---:|---:|
| qwen05_affine (0.5B) | ES técnico | 34,845 | **34,882 (+0,1%)** | 37,364 **(+7,2%)** |
| qwen05_affine (0.5B) | EN GPL-3 | 4,869 | **4,844 (−0,5%)** | 5,076 **(+4,2%)** |
| coder15_affine (1.5B) | ES técnico | 28,654 | **28,651 (−0,0%)** | 29,369 **(+2,5%)** |

- **int4 como lookup NO es gratis**: +2,5–7,2% PPL y deriva semántica visible
  en generación codiciosa (p. ej. bucles/repeticiones de prompt).
- **int8 por fila es indistinguible de bf16** en PPL (diferencias ≤0,1%, dentro
  del ruido; en EN incluso levemente menor).

## Tamaño y velocidad
| Artefacto | `embed.bf16` | `embed.i8`+escalas | Ahorro | % del dir total |
|---|---:|---:|---:|---:|
| qwen05_affine | 272,3 MB | 136,7 MB | **135,5 MB** | 23% de 588 MB |
| coder15_affine | 466,7 MB | 234,0 MB | **232,8 MB** | 16% de 1432 MB |
| qwen3b_affine | 622,3 MB | 311,8 MB | **310,6 MB** (estimado) | 12% de 2558 MB |

- Decode/wall time sin penalización medible (qwen05 0,80 vs 0,78 s/prompt;
  coder15 2,20 vs 2,13 s/prompt; diferencias dentro del ruido térmico).
- Tokens greedy: int8 coincide con bf16 en 2/8 y 5/8 prompts a 32 tokens; las
  divergencias son la naturaleza caótica del greedy ante perturbaciones
  numéricas 1e-4, no una degradación (PPL lo confirma).

## Conclusión / propuesta
1. **Descartar int4 como lookup de embeddings** (calidad peor).
2. **Adoptar `embed.i8`+escalas fp32 por fila** como formato recomendado
   (con fallback a `embed.bf16` para compatibilidad): ahorra 12–23% del
   artefacto con calidad equivalente a bf16 y sin costo de decode.
3. Siguiente candidato de mejora: **Diamante con neuronas permutadas**
   (prefijo contiguo) + evaluación PPL/facts antes de tocar el kernel.

## Archivos reproducibles
- `benchmarks/aquifer_embed_int8/make_i8.py`: genera `embed.i8`/`embed.s8` y
  mide error de reconstrucción.
- `benchmarks/aquifer_embed_int8/ab_i8.py`: A/B de tokens greedy y tiempos.
- `benchmarks/aquifer_embed_int8/ppl_embed_variants.py`: PPL bf16/int8/int4.
- Parches prototipo (en `/tmp/opencode/aquifer_qembed/`, no versionados):
  `generate_aquifer_i8embed.cpp` y `generate_aquifer_qembed.cpp`.
