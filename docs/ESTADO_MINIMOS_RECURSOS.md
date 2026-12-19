# Estado ejecutivo — Correr Qwen2.5-1.5B-Instruct con mínimos recursos (CPU)

**Fecha:** 18 Dic 2026
**Stack:** `qwen-geometric` (C++23) · **Modelo:** Qwen2.5-1.5B-Instruct Q4_K_M GGUF · **CPU:** Intel i7-10510U (4C/8T, AVX2+F16C, L3 8 MB, 8 GB RAM, sin GPU)

## Configuración recomendada (calidad + mínimos recursos)
```bash
# Perfil único: activa tie embed (output Q6_K como embedding), ctx=256,
# DOT_DYN=1, DOT_MR=4, PREFILL_BATCH=32. No activa los labs de dominios.
qwen_geometric "prompt" --model qwen15-Q4_K_M.gguf --chat --profile min-resources -t 0 -n 64
# O equivalente por variables de entorno:
#   QGEO_TIE_EMBED=1  --ctx 256  --repl-json  (caché exacta 0 ms + prefijo KV)
```
`--profile baseline` mantiene el comportamiento histórico (necesario si se usan
tablas `SGGATE31/SGCACH17` calibradas sin tie embed). Los labs de dominios
(`--gate-domain`, `--cache-table`, `--bias-domain`, `--steer-domain`) siguen
siendo opt-in y no forman parte del perfil de recursos.

## Números clave (Q4_K_M + `QGEO_TIE_EMBED=1`, `--ctx 256`)
- **RSS pico real:** ~**993 MB** (vs 1119 MB sin tie; Q3_K_M ~935 MB pero pierde calidad).
- **Calidad 50 hechos (protocolo qwen-quant-lab):** **35/50 estricto, 38/50 alias** = idéntico al baseline; Q3_K_M 28/50; Q3_K_S 23/50 → 3-bit descartado.
- **Prefill chat ~40 tokens:** ~**1,06–1,43 s** según turbo (era ~1,92 s al inicio; Fase A fusión QKV/Gate+Up+SwiGLU + MR=4 + kernel dinámico block-major; pérdida 0 bit, hash de salida idéntico).
- **Decode:** ~**70–82 ms/token** (~10–11 tok/s) en bomba; bus ~17–18 GB/s cerca del techo (~17,25 GB/s medido en escaneo puro).
- **Caché exacta REPL:** 0 ms, lossless, acotada 4096 entradas.
- **Caché prefijo KV LCP:** prompts repetidos 4168→2986 ms; con gate activo segundo prompt 0.14 ms.
- **Speculative n-gram lossless:** `QGEO_SPEC=1` (opt-in; no conviene por defecto, aceptación baja en QA).

## Qué está verificado y qué NO usar
- **Usar:** Q4_K_M + `QGEO_TIE_EMBED=1` + `--ctx` ajustado; `--repl-json` con caché exacta/prefijo KV; Fase A + MR4/dinámico (todo lossless).
- **Descartado con datos:** `Q3_K_M`/`Q3_K_S`/`Q2_K`/`Q4_K_S` para uso general; caché semántica `h_0` como auto-hit (16/52 falsos positivos en 42 paráfrasis + 52 negativas duras); sublayer skipping/early-exit estático training-free (1 capa FFN deriva a inglés, 4+ colapsa); logit biasing estático BPE y steering 1D; prefetch disperso (`QGEO_PF=1` empeoró decode); draft model 0.5B en CPU.
- **Opcional/lateral:** `OodGate` determinista (MVP guardrail, no objetivo recursos), `QGEO_SPEC` solo en cargas repetitivas.

## Próximos refinamientos opcionales
- Layout explícito `xq_blk[nb][M][256]` en L1d + acumulación `int32` por superbloque (retorno esperado menor tras Fase B).
- Medir contra `llama-bench` como benchmark externo en la misma CPU (no instalado en este entorno).
- Evaluación de corpus PPL/KL + `imatrix` para 3-bit si algún día se necesita < 900 MB RSS.
