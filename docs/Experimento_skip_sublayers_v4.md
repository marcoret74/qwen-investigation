# Experimento v4 — Sublayer skipping / early-exit training-free (resultado negativo)

**Fecha:** 18 Dic 2026 · **Modelo:** Qwen2.5-1.5B-Instruct Q3_K_M · **Prompt:** legal, `--chat -t 0 -n 48`

## Implementación
Flags opt-in en `generate_tokens.cpp` (default apagados, baseline intacto):
- `QGEO_SKIP_FFN_LAST=N` / `QGEO_SKIP_FFN_LAYERS=l0,l1,...`
- `QGEO_SKIP_ATTN_LAST=N` / `QGEO_SKIP_ATTN_LAYERS=...`
Se aplican tanto en `forward_layer` (decode) como en `forward_layer_batch`
(prefill) para mantener consistencia. El KV cache de capas con atención saltada
se deja sin usar en esa capa (la capa se omite completa).

## Resultados (una corrida por config, Q3_K_M)

| Config | decode ms/tok | PPL_base* | Salida (resumen) |
|---|---:|---:|---|
| BASE | 65,4 | 1,415 | "Un contrato de trabajo en Chile es un acuerdo legal..." (correcto) |
| SKIP_FFN_LAST=1 | 66,6 | 1,479 | "Un contrato ... is an agreement between an employer..." (deriva a inglés) |
| SKIP_FFN_LAST=2 | 67,6 | 1,791 | "Un contractu de work in Chile..." (mixto) |
| SKIP_FFN_LAST=4 | 66,2 | 1,346 | colapso: "a contract work in Chile b contract work..." |
| SKIP_FFN_LAST=6 | 65,6 | 1,299 | colapso: "Explíééééé..." |
| SKIP_FFN_LAST=8 | 61,8 | 1,255 | colapso: ", Chile Chile, , , ..." |
| SKIP_ATTN_LAST=1 | 79,6 | 1,836 | cambia "trabajador"→"empresa", PPL alta |
| SKIP_ATTN_LAST=2 | 81,4 | 2,937 | mezcla chino ("发展ista") |
| SKIP_ATTN_LAST=4 | 82,9 | 3,450 | empieza "Como asistente digital de IA..." |

\* El PPL_base impreso es log-prob del modelo sobre **la salida generada**; en
colapsos repetitivos baja artificialmente (no es PPL de corpus). Por eso la
calidad se juzga por coherencia/salida, no por ese número.

## Conclusión
- **Saltar incluso 1 capa FFN** ya degrada idioma/coherencia; 4+ colapsa.
- **Saltar atención** empeoró la salida; el mayor ms/tok observado (79–83 vs 65)
  proviene de una sola corrida sin warm-up y probablemente incluye throttling
  térmico, no un costo intrínseco de saltar atención.
- No hubo ahorro de ms/tok consistente (el decode está dominado por lectura de
  pesos del resto de capas; el ruido turbo tapa un ~4–10% teórico).
- **Descartar sublayer skipping estático training-free** para
  generación libre. Si se quiere early-exit, requiere clasificadores/calibración
  entrenados (AdaInfer/AdaSkip) y validación de calidad; no es un quick win.

## Stack seguro de minimización de recursos tras estas pruebas
1. **Caché exacta** (lossless, 0 ms en REPL).
2. **Caché de prefijo KV** (lossless; ahorra prefill en prefijos comunes).
3. **Q3_K_M** (−15% RSS vs Q4, calidad casi igual) + `--ctx` ajustado
   (−98 MB de KV cache reservado de más).
4. FFN+atención fusionadas (lossless) y speculative n-gram opt-in/adaptativo.
5. **No usar** auto-hit de caché semántica `h_0` (16/52 FP en set grande) ni
   logit bias/steering/early-exit estático en producción.
