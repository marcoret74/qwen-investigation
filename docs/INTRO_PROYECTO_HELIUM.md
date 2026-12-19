# Intro del proyecto para Gemini Helium

**Para:** Gemini Helium (conversación de contexto / onboarding)
**De:** Marquito (Semantic Geometry Software & AI SpA, semgeo.cl) + DeepSeek (agente opencode)
**Fecha:** 18 Dic 2026

## 1. Quién y qué
- **Marquito**, Rancagua, Chile. Fundador de Semantic Geometry. Ingeniero de software / analista de datos.
- **Objetivo rector actual:** correr modelos **Qwen2.5-1.5B-Instruct 4-bit en CPU** con la **menor cantidad posible de recursos** (RAM, ms/token, energía) y la **mejor calidad** posible. **No** es un proyecto de dominios específicos; la eficiencia de inferencia es el norte.
- **Hardware:** Lenovo IdeaPad, **Intel Core i7-10510U** (4C/8T Comet Lake, AVX2+FMA+F16C, sin AVX-512/VNNI), L1d 32 KB, L2 256 KB, **L3 8 MB**, 8 GB RAM, sin GPU, Ubuntu.
- **Modelo base:** Qwen2.5-1.5B-Instruct GGUF Q4_K_M (1060 MiB, hidden 1536, 28 capas, 12 Q heads / 2 KV heads, FFN 8960, vocab 151936, RoPE base 1e6). En `qwen-quant-lab/models/` hay Q4_K_M, Q3_K_M, Q2_K; en `qwen-investigation/models/` generamos Q4_K_S, Q3_K_S y tablas propias.

## 2. Repos y artefactos
- `qwen-analisis/qwen-geometric/` — **motor de inferencia C++23 propio** (`build.sh` en `qwen-analisis/`, CMake también). Arquitectura hexagonal (domain/ports/infrastructure/application). CLI `qwen-geometric/build/qwen_geometric`.
- `qwen-investigation/` — investigación, docs, benchmarks, modelos/tablas, scripts:
  - `docs/Perfil_recursos_Qwen_v1.md` — perfil de recursos y Fase 0 Helium.
  - `docs/PoC_semantic_cache_v2.md` — caché semántica (incluye refutación 2g).
  - `docs/REFUTA_logit_biasing_estatico.md` — resultado negativo Carril 2.
  - `docs/Experimento_skip_sublayers_v4.md` — resultado negativo early-exit/skip.
  - `docs/agy_code_review_20261218.txt` — code review de Gemini Hydrogen y fixes aplicados.
  - `docs/agy_helium_20261218.txt` + `docs/plan_eficiencia_qwen_geometric_helium.md` — primera charla con Helium y su blueprint AVX2.
  - `benchmarks/` — artefactos reproducibles de todos los PoC.
  - `models/sg_gate_v31.bin`, `models/sg_cache_v3.bin` (SGCACH17 int8), `models/sg_cache_v1/v2.bin`, `models/qwen15-Q4_K_S.gguf`, `models/qwen15-Q3_K_S.gguf`.

## 3. Historia en una página (qué se probó y qué sobrevivió)
### Carril 2 — Gobernanza semántica (explorado y cerrado como MVP lateral)
- Se probó logit biasing estático en tokens BPE (v2.1–v2.4: P aleatoria, ejes canónicos, bola kNN, ejes In-Domain vs Fondo sin tanh, régimen top-5%, zona neutral, controles RAND/ORACLE): **REFUTADO** con datos; adherencia era jugable y ningún umbral funcionaba. Evidencia en `docs/REFUTA_logit_biasing_estatico.md`.
- Se probó steering en hidden state (v3.0 final_logits; v3.1 direcciones contrastivas en h_0; v3.2 capa 15): h_15 redirige tópico pero con tradeoffs de idioma/PPL; no apto para producción.
- **OODGate determinista en `h_0 - μ_global` (1536D)** y **SemanticCache** quedaron como MVP lateral:
  - Gate: 3-way 12/12 en set chico formal, 95.8% binario por pares de score (ojo: 11/12 aceptados, 1 falso rechazo canónico C++ en test; en chat coloquial baja el score; threshold 0.2082 elegido en test → no sobrevender).
  - Caché semántica `h_0`: **refutada para auto-hit** en set ampliado (42 paráfrasis + 52 negativas duras: 40/42 hits pero **16/52 falsos positivos**; ningún umbral de coseno separa; ejemplo template C++17→C++23 cos 0.987). Solo la **caché exacta** es segura. Regla híbrida actual = exacta + guarda léxica pero **no auto-hit**.

### Carril 1 — Eficiencia real de inferencia (foco actual)
- **v2.0 GGUF real**: lectura secuencial 1.04 GiB Q4_K_M con prefetch software +4 bloques/8 líneas = 13.57→17.25 GB/s (+27%) en escaneo puro; en acceso disperso solo ~+3%; prefetch en `dequantizer.cpp` (`QGEO_PF=1`) empeoró decode −37% → descartado.
- **Perfil**: decode Q4_K_M ~55–97 ms/tok según turbo (ruido térmico); FFN ~65%, atención ~17%, lm_head ~12%. Con `--ctx 256` RSS 1119 MB vs default 2048; bajar `--ctx` ahorra ~98 MB.
- **Cuantización**: Q3_K_M −15% RSS pero **pierde 8/50 hechos** (27 vs 35) en qwen-quant-lab; Q2_K −15 hechos; Q4_K_S solo −18 MB y PPL prompt +7.9%; Q3_K_S generado (816 MiB, RSS ~896 MB, coherente en 1 prompt) **sin evaluar aún en 50 hechos**. **imatrix** pendiente.
- **Lossless implementado**: FFN gate+up+SwiGLU fusionado en decode; atención QKV fusionada; speculative n-gram lossless opt-in (`QGEO_SPEC=1`, order/max/adaptativo; en prompt aritmético aceptación 13.6% no acelera → usar solo en cargas repetitivas); caché de prefijo KV por LCP de tokens (`--repl-json`; prompt repetido 4168→2986 ms; con gate activo segundo prompt 0.14 ms); **caché exacta REPL** 0 ms acotada 4096.
- **Refutado**: sublayer skipping/early-exit estático training-free (1 capa FFN ya deriva a inglés, 4+ colapsa; atención peor); logit bias/steering; prefetch disperso; Q4_K_S/Q2_K.

## 4. Lo último que aportó Helium y ya se aplicó (Fase 0)
- **Embeddings atados**: verificado que el GGUF trae `token_embd.weight` Q4_K (125.2 MiB) y `output.weight` Q6_K (182.6 MiB) por separado; en Qwen2.5-1.5B están atados. Con `QGEO_TIE_EMBED=1` se usa `output.weight` como embedding y no se carga `token_embd`: **RSS Q4_K_M 1118.9 → 992.2 MB (−126.7 MB, −11.3%)**, salida coherente/mejor precisión. Opt-in.
- **Greedy real `-t 0`**: `main.cpp` pasaba `temperature=0.01f`, esquivaba la rama greedy de `sample_token` (alloc ~1.8 MB + 151936 `exp` + `partial_sort` por token). Corregido a `0.0f`.
- **`compute_ppl` opt-in** (`GenerationConfig`): no más 151936 `exp(double)` por token cuando no se pide PPL/`-v`/bias.
- **`f16_to_f32` con `_cvtsh_ss`** (F16C).
- **Bug UB**: `Tensor` no inicializaba `qtype_/layout_/num_elements_` (crash al usar Tensor default no cargado); corregido.
- **`GGUFLoader::quantization_info` bounds check**; enum IQ4_XS mal etiquetado (índice 15 es Q8_K; IQ* no soportado).

## 5. Prefill (próximo cuello) y Fase 1 en curso
Medición chat ~40 tokens, `--ctx 256`, Q4_K_M:
default (batch32, threads8, PF0) **1919 ms**; batch64 1737; batch96 1680; threads4 1666; PF1 1653. Desglose `[batch]`: **FFN 1656 ms (86%)**, QKV 204 ms (10.6%), atención 14.6 ms (0.8%).
Roofline Helium: FFN ~750 MB de pesos = 44–55 ms leerlos una vez; M=40 hace 46.2 GMACs en 1656 ms ~28 GMAC/s (~7–15% pico INT8 4 cores) → **compute/register-bound**; decode a 55 ms/tok mueve ~17.8 GB/s = techo del bus.
Blueprint Helium:
- **Fase A** (implementada recién en `forward_layer_batch`): QKV en un solo `parallel_for` con cuantización única de `b_norm_`; Gate+Up+SwiGLU fusionados en un `parallel_for` por filas con SwiGLU dentro; `matmul_batch` sin `Y.assign(0)` y con helper `quantize_batch_activations`; `prefill_batch` default 64. Verificado salida/PPL idénticos a pre-Fase1 en Q4_K_M y tie; la medición inmediata de prefill dio ~2.15 s (probablemente throttling térmico; hay que re-medir con A/B intercalado y warmup).
- **Fase B pendiente (mayor retorno, estimado ~450–850 ms)**: `dot_rows_q8` para M>8 re-desempaqueta pesos `ceil(M/8)` veces (dot_q6_k_q8_m<8> usa 19 YMM vivos >16 → spilling; dot_q4 13 + temporales); acumulación `int32` por superbloque es segura; bajar `MR=4`; transponer activaciones a block-major `xq_blk[nb][M][256]` (~12.7 KiB para M=40 cabe en L1d) y procesar chunks de filas × bloque reutilizando cada bloque de pesos una vez; `Y.resize` sin zero-fill.
- **Fase C**: repacking 4×8/8×8 tipo llama.cpp solo si hace falta.
- Nota: `dot_rows_q8` solo tiene camino batcheado AVX2 para Q4_K/Q6_K; **Q3_K cae al fallback** M veces → no comparar prefill Q3_K vs Q4_K hasta agregar kernel batcheado Q3_K.

## 6. Reglas del proyecto / preferencias de trabajo
- **Honestidad radical con datos**: nada de sobrevender; siempre controles (RAND, ORACLE, negativas duras), determinismo SHA-256, salidas reproducibles.
- **No auto-engaño**: métricas de adherencia sin coherencia no sirven; PPL sobre salida generada no es PPL de corpus; sets chicos inflan.
- **Recursos primero**: lossless y medible > heurísticas que degradan; no entrenar nada por ahora sin presupuesto GPU; sin GPU.
- **Para responder**: sé concreto, priorizado, cita archivos:línea; distinguí evidencia de especulación; no edites ni ejecutes comandos en modo lectura/plan.

## 7. Próximos pasos abiertos
1. Re-medir Fase A prefill con A/B intercalado/warmup vs baseline y con `--ctx 256`, threads 4 vs 8, batch 64.
2. Implementar Fase B de kernel AVX2 (`dot_q4/q6_k_q8_m`) con validación `test_qdot`/`test_batch` y medir PPL/salida idéntica.
3. Decidir cuantización: Q3_K_S en 50 hechos + PPL corpus + KL/top1 + imatrix; no adoptar sin datos.
4. Solo después: KV F16/Q8 si ctx≥2048, repacking, o modelo ternario nativo si se puede cambiar pesos.
5. Cosas refutadas: NO reabrir caché semántica `h_0`, skip/early-exit estático, logit bias/steering 1D, prefetch disperso, draft 0.5B.
