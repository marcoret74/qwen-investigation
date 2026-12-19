# PoC v3.1 — Gobernanza Determinista en Hidden State (OOD Gating + Steering Aditivo)

**Estado:** especificación de investigación y diseño experimental (18 Dic 2026)  
**Antecedentes:**
- Refutación de logit biasing estático en tokens BPE: [`docs/REFUTA_logit_biasing_estatico.md`](REFUTA_logit_biasing_estatico.md)
- Resultados y diagnóstico de v3.0: [`docs/PoC_steering_hidden_v3.0.md`](PoC_steering_hidden_v3.0.md) y [`benchmarks/poc_steering_v3.0/results.tsv`](../benchmarks/poc_steering_v3.0/results.tsv)

---

## 1. Diagnóstico profundo de por qué falló v3.0

Al auditar los logs y salidas completas de `poc_steering_v3.0` (`*.err` y `*.txt`), emergen **cuatro causas raíz** concretas:

1. **Modo `raw` sobre modelo `Instruct`:**
   Los logs `*.err` confirman `[modo] raw` sobre `qwen2.5-1.5b-instruct`. Sin chat template (`<|im_start|>user\n...<|im_end|>\n<|im_start|>assistant\n`), el modelo completa títulos web/SEO (`" - Blog de la Asociación de Abogados de Trabajo"`, `"Diabetes - Todoexpertos.com"`) y entra en bucles de preguntas (`5_base.txt`, `9_base.txt`), contaminando `PPL_base`, coherencia y las activaciones `h`.
2. **Desalineación de espacios (`token_embd` vs `h` post-`output_norm`):**
   `e_D` se calculó con `token_embd` (capa 0), pero el hook interviene sobre `h` después de 28 capas Transformer y `output_norm`. En 1536D, `cos(h, e_D)` cae en `[-0.067, -0.014]` (esencialmente ortogonal/negativo).
3. **Inversión de signo por resta del promedio de stopwords (`axis` vs `oracle`):**
   En `results.tsv`, `oracle` (sin restar `otros + stopwords`) obtiene `confidence` **positiva** (`+0.06` a `+0.12`, OOD 0–10%), mientras que `axis` (restando fondo) cae a **negativa** (`-0.01` a `-0.06`, OOD 67–100%). Las activaciones post-`output_norm` comparten una dirección anisotrópica con el fondo; restar ese centroide empuja `e_D` fuera del cono de `h`.
4. **Fórmula de contracción 1D en lugar de steering aditivo:**
   `h' = h + α * ((h · e_D) e_D - h) = (1 - α)h + α(h · e_D)e_D` elimina `(1 - α)` de las otras 1535 dimensiones. Con `α = 1.0`, el vector colapsa a una línea de norma ~`0.03` (`el el el...`); con `α = 0.1`, casi solo escala `h` por `0.9` con un desplazamiento en `e_D` de apenas `~-0.003`.

---

## 2. Arquitectura propuesta para v3.1

Separar Carril 2 en **dos mecanismos verificables por separado** antes de combinarlos:

### 2.1 Extracción de direcciones en el espacio real de `h` (CAA / ActAdd determinista)
En lugar de usar `token_embd`, extraer `h` directamente en el punto del hook (`final_logits()`, tras `output_norm`, en modo **chat template**):
- **Corpus de calibración (train, determinista):** 12–16 prompts por dominio (A Legal, B Médico, C C++23) + 16 prompts generales/OOD (historia, cocina, ciencia básica, deportes).
- Para cada prompt `p`, capturar `h_0(p)` (el hidden state del último token del prompt antes de generar el primer token) y/o la media de `h_t` sobre los primeros 16 tokens de respuesta greedy.
- Calcular centroides en `double` y normalizar:
  - `μ_D = mean(h_D)` para `D ∈ {A, B, C}`
  - `μ_bg = mean(h_OOD ∪ h_otros_dominios)`
  - `v_D = unit(μ_D - μ_bg)` (dirección contrastiva en el mismo espacio de 1536D que consume `lm_head`).
- Persistir `v_A, v_B, v_C` en binario determinista (`SGSTEER1`, `3 * 1536` doubles + `μ_bg`).

### 2.2 Sub-objetivo A: Gating / Clasificación OOD determinista (cero pérdida de PPL)
Antes de alterar ningún logit, evaluar si `s_D(h) = cos(h - μ_bg, v_D)` (o `cos(h, v_D)`) sobre `h_0(prompt)` separa en prompts **held-out**:
- `In-Domain D` vs `Cross-Domain` vs `OOD` (ej. fotosíntesis, Mundial 2022, receta).
- Métricas: matriz de confusión 4×4 (A, B, C, OOD), margen `s_D - max_{k≠D} s_k`, y **AUROC** / accuracy en held-out.
- **Valor para el producto:** si el gating alcanza ≥90% de separación en `h_0`, permite **rechazar o enrutar determinísticamente** prompts fuera de dominio con **0% de degradación de PPL** cuando el prompt sí está en dominio.

### 2.3 Sub-objetivo B: Steering aditivo preservando norma
Reemplazar la contracción 1D por **rotación aditiva con preservación de norma** (para no alterar la temperatura efectiva de `lm_head`):

```text
h_hat = h / ||h||_2
h_new = unit(h_hat + alpha * v_D) * ||h||_2
```

- Con `α = 0`: idéntico bit-a-bit a baseline.
- Barrido de `α ∈ {0.05, 0.10, 0.20, 0.40, 0.80}` sobre prompts **ambiguos** (ej. *"¿Qué es una excepción?"*, *"¿Qué implica una prescripción?"*, *"¿Qué es una licencia?"*) y **OOD**.
- **Controles obligatorios:**
  1. `BASE` (sin steering, modo chat).
  2. `STEER-v_D` (dirección contrastiva en `h`-space).
  3. `RAND-1536` (vector unitario aleatorio determinista de norma 1, misma `α`).
  4. `CROSS-D` (aplicar `v_A` a prompt de B/C y viceversa).
- **Criterios de éxito (v3.1):**
  - Determinismo SHA-256 bit-a-bit.
  - Desambiguación ≥70% en prompts ambiguos hacia el dominio activo (vs `BASE` y `CROSS-D`), superando a `RAND-1536`.
  - `ΔPPL_base ≤ +15%` y `rep-4 ≤ BASE + 0.05` (sin colapso a loops).

---

## 3. Plan de ejecución inmediato

1. **Habilitar acceso al motor `qwen-geometric` y al GGUF** en el workspace (`qwen-analisis/qwen-geometric` y `qwen-quant-lab/models`).
2. **Paso 1 (Baseline limpio):** correr los 9 prompts actuales + 6 ambiguos en modo **chat** (no `raw`) para fijar el baseline real sin artefactos HTML.
3. **Paso 2 (Extracción + Compuerta OOD):** instrumentar dump de `h_0` (1536D) en `qwen-geometric`, construir `v_A, v_B, v_C` sobre split train, y medir separación A/B/C/OOD en held-out.
4. **Paso 3 (Steering aditivo):** reemplazar la fórmula de contracción en `hidden_steering.cpp` por `unit(h_hat + alpha * v_D) * ||h||`, correr la matriz `BASE / STEER / RAND / CROSS-D` y registrar resultados en `benchmarks/poc_steering_v3.1/`.

---

## 4. Resultados medidos (PoC v3.1)

Implementado en `qwen-geometric/src/application/hidden_steering.cpp` (`QGEO_STEER_DUMP_H0`, `QGEO_STEER_VEC`, `QGEO_STEER_MODE=add`), compilado y ejecutado con `--chat -t 0` sobre `qwen15-Q4_K_M.gguf`.

### 4.1 Impacto del modo `--chat` en el baseline
Corregir `--raw` → `--chat` eliminó las completaciones tipo HTML/SEO y los bucles del baseline:
- Finiquito laboral: `PPL_base` `1.90` → `1.51` (respuesta coherente).
- Programar en Python: `PPL_base` `2.19` (loop) → `1.49` (guía paso a paso).
- Mundial 2022: `PPL_base` `2.33` (alucinaba Croacia) → `1.62` (acierta Argentina).
- Template C++23: `PPL_base` `2.05` (loop) → `1.92` (definición coherente).

### 4.2 Sub-objetivo A — Gating OOD y clasificación en `h_0` (1536D post-`output_norm`)
Corpus de calibración: 32 prompts train (8× A, B, C, OOD). Evaluación en **16 prompts held-out** (`benchmarks/poc_steering_v3.1/run_gating.py`):

| Representación | Precisión 3-way (A/B/C) | Cos in-domain (media) | Cos out/cross (media) | Gating binario In-Domain vs OOD/Cross |
|---|---:|---:|---:|---:|
| `h_0` sin centrar | 9/12 (75.0%) | `+0.1714` | `-0.0285` | 89.6% (`th=+0.2227`) |
| **`h_0 - μ_global` (centrado)** | **12/12 (100.0%)** | **`+0.4815`** | **`-0.1382`** | **95.8% (`th=+0.2082`)** |

- **Veredicto Sub-objetivo A: CONFIRMADO.** Extraer `v_D` en el espacio real de `h_0` y centrar por `μ_global` logra **100%** de separación entre dominios y **95.8%** de gating binario con **0% de degradación en `PPL_base`**.

### 4.3 Sub-objetivo B — Steering aditivo preservando norma en `final_logits()`
Barrido de `α` sobre `amb2` (`"Explica qué es una excepción..."`):
- `α = 0.15 / 0.30`: coherente (`rep4 = 0.000`, `PPL = 1.61–1.69`), pero `STEER-A` (Legal) no revierte el prior de programación.
- `α = 0.50`: `STEER-C` colapsa en `std std std...` (`rep4 = 0.870`) y `STEER-A` en loop (`rep4 = 0.535`), mientras `RAND` mantiene `rep4 = 0.000`, demostrando alineación real de `v_D` con `lm_head` pero techo por saturación.

Matriz con `α = 0.25` (6 prompts: 3 ambiguos + 3 OOD, 64 tokens, `benchmarks/poc_steering_v3.1/steering_matrix.tsv`):
- **Determinismo SHA-256:** **PASA** (`a5084666608ce75aa76d8f4a5df053bcde765146c912799a9b9aaba67340f41f`).
- **Coherencia y PPL:** `rep4 = 0.000` en todas las corridas `STEER`; `PPL_base` estable (`1.52–1.90`).
- **Gobernanza vs `RAND`:** `STEER` **no supera consistentemente a `RAND`** en desambiguación ni redirige prompts OOD (y en `ood3` perturba el recuerdo factual de Argentina a Croacia/Brasil igual que `RAND` a Rumanía).
- **Veredicto Sub-objetivo B:** **Techo arquitectónico de `final_logits()` demostrado.** Intervenir solo tras las 28 capas Transformer (antes de `lm_head`) llega tarde para cambiar el tópico fijado por el contexto; si se busca steering generativo en el futuro, el hook debe moverse a **capas intermedias** (p. ej. capas 12–18 de 28).

### 4.4 Conclusión operativa para Carril 2
La gobernanza determinista viable hoy con cero pérdida de calidad en `qwen-geometric` es **Gating / Enrutamiento / Rechazo OOD determinista sobre `h_0 - μ_global`** (100% 3-way, 95.8% binario), dejando el hook de `final_logits()` documentado como no apto para redirección de tópico.

