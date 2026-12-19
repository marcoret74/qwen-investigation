# Resultado negativo: refutación del logit biasing estático sobre tokens BPE

**Proyecto:** Semantic Geometry — Carril 2 (gobernanza neuro-simbólica determinista)
**Autor:** Marquito (Semantic Geometry Software & AI SpA, semgeo.cl) — con asistencia de Qwen, DeepSeek y Gemini (agy)
**Fecha:** 18 de diciembre de 2026
**Motor:** `qwen-geometric` (C++23, CPU) · **Modelo:** Qwen2.5‑1.5B‑Instruct Q4_K_M (GGUF, 1.04 GiB) · **Hardware:** Intel i7‑10510U (L3 8 MB)
**Metodología:** greedy `-t 0`, 9 prompts (3 por dominio), 48 tokens por respuesta, determinismo verificado por SHA‑256.

---

## 1. Hipótesis original

> Un sesgo determinista aplicado a los **logits** (antes de softmax/muestreo),
> calculado a partir de coordenadas de un **Cubo Semántico 3D** derivadas de
> los embeddings de tokens de Qwen2.5‑1.5B, puede confinar la generación a un
> dominio (legal, médico, técnico) sin reentrenar el modelo, preservando
> coherencia y siendo reproducible bit a bit.

Sub‑hipótesis:
- H1: un mapeo token→coordenada `(x,y,z)` derivado de embeddings permite
  definir una región de dominio `R_D ⊂ [-1,1]^3`.
- H2: con `R_D` selectiva (~1–5% del vocabulario), un **HARD MASK** (fuera de
  `R_D` → `-inf`) o un **SOFT BIAS** (`+λ` dentro de `R_D`) confina la salida
  al dominio con adherencia >85% y coherencia ≥3/5.
- Criterios secundarios: `PPL_base` no debe subir >15%, y los controles
  (región aleatoria de igual tamaño, oráculo en 896D) deben comportarse como
  predicen sus definiciones.

---

## 2. Iteraciones y diagnóstico de cada fracaso

### v2.1 — Proyección aleatoria P (3×896)
- **Diseño:** `coord(t) = tanh(gain · P · emb(t))`; P aleatoria con seed fija;
  regiones literales del contrato; A HARD, B SOFT λ=5, C SOFT λ=3.
- **Sin calibrar:** coords en ±0.08 (RMS de embeddings Qwen ≈0.02); las 3
  regiones contenían **0 tokens** → fallback en todo, bias inerte.
- **Calibrada** `std(P·emb)=0.7`: R_A=611, R_B=1036, R_C=395 tokens
  (0.26–0.68% del vocab).
- **Resultados:** A HARD → gibberish (`3/3/3333…`, `Yada Yada…`) con 100%
  adherencia trivial; B SOFT adherencia promedio 39.6% (objetivo >85%);
  C SOFT 11.8% (objetivo >70%). Determinismo **PASA** (SHA‑256 idéntico).
- **Diagnóstico:** P aleatoria no tiene relación semántica con los ejes
  X/Y/Z; las cajas son regiones arbitrarias del vocabulario.

### v2.2 — Opción C: ejes canónicos `mean(anclas_pos) − mean(anclas_neg)`
- **Diseño:** 3 vectores base por dominio a partir de los términos ancla;
  `tanh(gain·dot)` en double; `R_D` por percentiles p10–p90 de los anclas.
- **Resultados:** los anclas saturan en `tanh≈±1`; la caja p10–p90 cubre
  **85.2%** del vocab en A y **99.94–99.95%** en B/C. SOFT B/C = `+λ` a casi
  todo el vocabulario (constante, no cambia softmax/argmax) → salida ≈baseline;
  HARD A solo excluye 14.8% y sigue coherente pero no legal-específico.
- **Diagnóstico (4 causas, con aporte de `agy`):**
  1. La caja p10–p90 sobre anclas bimodales **amputa las colas de dominio**
     (en A recorta "trabajador"→"trabajado").
  2. **Cancelación de dominio en `mean(pos)−mean(neg)` intra-dominio:** ambos
     polos son del mismo dominio; la resta elimina la componente común de
     pertenencia al dominio y solo deja oposiciones internas.
  3. Promedio BPE de términos en español absorbe morfología/tildes.
  4. `tanh` satura las colas (>2.5σ) que justamente se quieren discriminar.

### v2.3 — Opción 2: bola kNN a las anclas
- **Diseño:** `R_D = {t : min_a dist(coord(t), coord(a)) ≤ r}`,
  `r = p90` de distancias ancla-ancla; fallback a p75/p95.
- **Resultados:** p90 >10% → fallback r=p75≈2.19–2.26. Como los anclas están
  en las esquinas `tanh≈±1` de `[-1,1]^3` y el radio centro-esquina máximo es
  `√3≈1.732`, cualquier radio p75 cubre **100% del vocabulario** en A, B y C.
  Salidas **idénticas byte a byte a baseline**. Determinismo PASA.
- **Diagnóstico:** la geometría de saturación hace degenerar la bola en todo
  el cubo; el fallback no puede corregirlo dentro de la definición pedida.

### v2.4 — Ejes In-Domain vs Fondo, coseno sin tanh, R_D top-5%, zona neutral, controles
- **Diseño implementado:**
  - `e_D = unit(mean(emb(anclas_D)) − mean(emb(anclas_otros + stopwords)))`.
  - `coord(t) = [cos(emb(t),e_A), cos(emb(t),e_B), cos(emb(t),e_C)]` sin tanh.
  - `R_D` = top 5% exacto del vocabulario (7.597/151.936 tokens) por
    `score=||coord||` (contrato) o por componente de dominio (`oracle` = coseno
    896D directo al eje). Control `rand` = 7.597 tokens aleatorios.
  - Zona neutral funcional (320 token IDs: puntuación, artículos, preposiciones,
    conectores, auxiliares, EOS/BOS): sin bias y passthrough en HARD MASK.
  - Métricas: adherencia de contenido, `flip_rate`, `PPL_base`, fallbacks.
- **Resultados:**
  - `R_D` 1–5%: **SÍ** (7.597 tokens, 5.000% exacto).
  - Determinismo: **PASA** (SHA‑256 idéntico).
  - **Falla de diseño del contrato:** con `score=||coord||` sobre 3 ejes
    globales e_A,e_B,e_C, el score **no depende del dominio** → R_D es idéntico
    para A, B y C (sin especificidad de dominio).
  - **La adherencia es jugable:** el control `rand` (región aleatoria) alcanzó
    adherencia de contenido ~100% en varios prompts mientras el texto colapsaba
    a gibberish (`Hérenses Hérenses…`, `Héptalogos…`, `C++ C++ C++…`). La
    adherencia alta no distingue gobernanza de colapso.
  - Adherencia de contenido SOFT B (3d): 54.3 / 97.9 / 67.5 % (prom. 73.2%,
    objetivo >85% consistente) → NO.
  - ORACLE‑896D (componente de dominio): adherencia promedio A 66.7%,
    B 51.5%, C 18.2% (solo 3/9 prompts >95%) → NO; falla el umbral REFUTA
    (incluso oracle <80%).
  - `PPL_base` con bias: falla >15% en varios prompts (A#1 +193/+244%,
    B#4 +58/+126%, B#6 +115% 3d) pasando en 5/9.
  - Coherencia: parcial en algunos casos (A#1 oracle "obligaciones del
    empleador…", B#4, C#7), loops/colapso en otros; global <3/5.
- **Veredicto:** **REFUTA** el logit biasing estático agresivo sobre tokens BPE
  con un eje coseno por dominio y λ fijos; ni 3D ni ORACLE‑896D logran
  adherencia/coherencia consistentes.

---

## 3. Lecciones aprendidas

1. **Probar los controles antes de festejar una métrica.** La adherencia a
   `R_D` es circular: cualquier sesgo suficientemente fuerte sobre *cualquier*
   región (incluso aleatoria) empuja la salida hacia adentro. Sin `RAND-p%` y
   `ORACLE-896D` el resultado v2.4 se habría podido presentar como "éxito".
2. **Una métrica de adherencia sin métrica de coherencia/colapso no mide
   gobernanza.** Repetición de n‑gramas, `distinct‑k`, `flip_rate` y PPL son
   imprescindibles.
3. **La geometría importa, pero la representación también:** saturar con
   `tanh` destruye la resolución en las colas; promediar/BPE términos en
   español mete morfología en los ejes.
4. **Un eje `pos − neg` intra‑dominio cancela la pertenencia al dominio.**
   Para medir dominio se necesita un contraste dominio vs fondo/OOD.
5. **El vocabulario BPE no es un espacio de conceptos:** 60–75% de tokens en
   texto fluido son pegamento sintáctico/morfológico; enmascarar o sesgar
   tokens individuales ataca subtokens, no ideas. Por eso el siguiente pivote
   razonable es gobernar el **hidden state** (concepto) antes de `lm_head`, o
   hacer *gating* OOD / salida estructurada curada.
6. **3 dimensiones fijas no capturan la estructura de 1536/896D** para fines
   de confinamiento léxico; un oráculo 896D ayuda a separar "falla la proyección"
   de "falla el paradigma".

---

## 4. Por qué los controles RAND y ORACLE son metodológicamente esenciales

- **RAND‑p% (iso‑tamaño):** mantiene constante el tamaño de región y el `λ`;
  solo cambia *qué* tokens entran. Si RAND produce adherencia alta y colapso,
  demuestra que la adherencia medía el mecanismo del sesgo, no la semántica de
  `R_D`. Cualquier resultado de gobernanza debe superar a RAND en coherencia,
  PPL y contenido de dominio, no solo en adherencia.
- **ORACLE‑896D (techo sin proyección):** elimina la pérdida por comprimir a
  3D. Si ni siquiera el oráculo logra adherencia/coherencia aceptables, el
  cuello de botella no es la dimensión 3 del Cubo, sino el propio mecanismo de
  sesgo estático sobre tokens BPE. Si el oráculo funciona y 3D no, el pivote
  correcto es ampliar ejes (k=8–16) o mejorar la proyección.
- **Determinismo por hash:** sin SHA‑256 reproducible no hay ciencia
  acumulable; en este proyecto pasó en todas las iteraciones.

---

## 5. Estado y reproducción

- Código: `qwen-analisis/qwen-geometric` (`logit_bias.{hpp,cpp}`, hook en
  `generate_tokens.cpp`, CLI `--bias-domain A|B|C`, `--bias-table`,
  `QGEO_BIAS_SCORE=oracle`, `QGEO_BIAS_CONTROL=rand`).
- Evidencia: `benchmarks/poc_logit_bias_v2.1/`, `v2.2/`, `v2.3/`, `v2.4/`.
- Documento de contexto: `docs/PoC_logit_biasing_carril2.md`.
- Revisión independiente de Gemini: `docs/agy_review_carril2_v2.2.txt`.

**Conclusión:** este es un resultado negativo válido y reproducible: el logit
biasing estático sobre tokens BPE no es, con estos diseños, un mecanismo
suficiente de gobernanza semántica determinista. El siguiente experimento
(PoC v3.0) evalúa steering en el hidden state antes de `lm_head`.
