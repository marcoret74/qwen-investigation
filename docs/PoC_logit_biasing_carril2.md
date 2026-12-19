# Carril 2 — PoC: Logit Biasing Determinista por Coordenadas del Cubo SG

Estado: borrador de diseño (18 Dic 2026)
Motor objetivo: `qwen-geometric` (Qwen2.5-1.5B Q4_K_M, C++, CPU)

## 1. Punto de inyección en `qwen-geometric`

El generador ya expone el lugar exacto:

- `TokenGenerator::compute_logits(x)` devuelve `std::vector<float> logits`
  de tamaño `vocab_size` (151.936 para Qwen2.5).
- `TokenGenerator::sample_token(logits, temperature, top_p)` aplica greedy,
  temperatura y top-p.
- `TokenGenerator::final_logits()` produce los logits del último token.

El sesgo debe aplicarse **entre `compute_logits`/`final_logits` y
`sample_token`**, antes de temperatura/softmax:

```
z'_i = z_i + B_i(estado, politica)
```

donde `B_i` es el sesgo determinista para el token `i` en el paso actual.

## 2. Arquitectura determinista propuesta

### 2.1 Tabla token -> coordenada del cubo
Cada token del vocabulario `i` tiene una coordenada `C(i) = (x, y, z)` en
`[-1, 1]^3` (o una celda/subcubo Morton). Dos variantes:

- **A. Curada/lexical**: el Cubo define regiones por concepto/dominio y el
  vocabulario se mapea por listas de términos/ids. Determinista, auditable,
  pero requiere definiciones.
- **B. Derivada del modelo**: proyectar el embedding `token_embd[i]`
  (896-D) a 3 coordenadas mediante una matriz fija `P (3x896)` y normalizar
  a `[-1,1]`. Determinista si `P` es fija (p. ej. semillas/hash o PCA
  congelado). El Cubo se vuelve un índice geométrico de tokens.

### 2.2 Región de dominio (gobernalle)
Una política de dominio `D` define una región válida `R_D ⊂ [-1,1]^3`
(subcubo o unión de subcubos Morton) y un modo de sesgo:

- **Hard mask**: tokens fuera de `R_D` -> logit = -inf (solo tokens
  permitidos). Útil para vocabulario cerrado/plantillas.
- **Soft bias**: `B_i = -λ * d(C(i), R_D)` (distancia a la región) o
  `B_i = +λ * 1[C(i) ∈ R_D]`. Permite degradación suave sin bloquear.
- **Temperatura anisótropa**: escalar logits por coordenada/concepto.

### 2.3 Estados de error
- Si ningún token cae en `R_D`: fallback definido (subir λ, ampliar radio,
  o abortar con código de error; NO caer en silencio a generación libre).
- Registrar por paso: `step`, `domain`, `lambda`, `n_tokens_in_region`,
  `max_logit_in/out`, `hash` de las coordenadas para reproducibilidad.

## 3. Lo que necesito de Marquito (definiciones)

1. **Dominios / políticas concretas** para el PoC (ej. 2-3): nombre, lista de
   términos permitidos o rango `(x,y,z)` de la región, y si es hard mask o
   soft bias (λ sugerido).
2. **Qué significa exactamente (X, Y, Z)**: contrato semántico de cada eje
   (X concepto, Y antónimo/oposición, Z profundidad/abstracción) y si hay una
   función de mapeo término -> coordenada ya definida o hay que construirla.
3. **Catálogo/referencia** para ligar conceptos a tokens del vocabulario de
   Qwen2.5 (¿glosario/lista de términos por dominio? ¿o aceptamos el mapeo
   por embeddings del modelo?).
4. **Criterio de éxito del PoC**: p. ej. en un prompt de dominio médico/legal
   reducir tokens fuera de dominio X%, sin caer en degradación de perplejidad
   o repetitivo; conjunto de prompts de prueba + rúbrica.
5. **Restricción de determinismo**: confirmar que todo (coordenadas, región,
   sesgo, tie-breaking) debe ser reproducible bit-a-bit dado el mismo modelo.

## 4. Plan de implementación sugerido (cuando estén las definiciones)

1. Añadir `LogitBiasPolicy` (opcional en `GenerationConfig` o CLI) con
   `apply(logits, step, state)` puro y determinista, sin tocar el modelo.
2. `--bias-policy <archivo>` en CLI de `qwen-geometric`; cargar reglas
   (región + lambda + modo). Sin archivo => comportamiento actual idéntico.
3. Instrumentar logits pre/post bias y métricas (`logit_bias_ms`).
4. Pruebas de regresión: con `B=0` los logits deben ser bit-idénticos a
   baseline (Greedy con `-t 0`).
5. Banchmarks: mismo prompt/tokens con y sin sesgo; medir tok/s y adherencia.

## 4b. Implementación realizada (PoC v2.1)

- Archivos nuevos en `qwen-analisis/qwen-geometric`:
  - `include/qwgeo/application/logit_bias.hpp`
  - `src/application/logit_bias.cpp`
- `LogitBiasPolicy::build(model, "A"|"B"|"C", tabla_bin)`:
  - Proyección determinista `coord(t) = tanh(gain * P · emb(t))` en `double`.
  - `P` 3x896 con xorshift64* de seed fija `0x5E6E54C0DE202612`.
  - **Calibración determinista**: los embeddings de Qwen2.5-1.5B tienen RMS
    ~0.02; con `P` unitario sin ganancia las coordenadas quedan en ±0.08 y
    las 3 regiones del contrato contienen 0 tokens. Se calcula el RMS global
    de `token_embd` (double) y se fija `gain` para que `std(P·emb)=0.7`, de
    modo que las coordenadas cubran [-1,1].
  - Tabla `token_id -> (x,y,z)` binaria (`SGCOORD1`, 3 doubles por token).
- Hook en `TokenGenerator::generate()`: `bias_policy_->apply(logits, i)` antes
  de `sample_token`, y `record_token(token)` tras muestrear.
- CLI: `--bias-domain A|B|C` y `--bias-table PATH`; imprime en stderr
  `modo`, `region_tokens`, `fallbacks`, `tokens`, `dentro`, `adherencia %`.
- Dominios del contrato implementados tal cual (región = caja de literales):
  - A hard mask; B soft +5.0; C soft +3.0; fallbacks definidos.

## 4c. Resultados de la corrida PoC v2.1 (Qwen2.5-1.5B Q4_K_M, greedy -t 0, n=48)

### Hallazgo previo: calibración de la proyección
- Con `P` aleatoria `±1/sqrt(H)` sin ganancia: coordenadas en ±0.08 (RMS de
  `token_embd` ≈ 0.02), las 3 regiones del contrato contenían **0 tokens**
  → fallback en los 3 dominios, bias sin efecto.
- Calibrando `std(P·emb)=0.7` (RMS global de `token_embd` en double):
  - R_A (legal): 611 tokens (0.40% del vocab)
  - R_B (médico): 1036 tokens (0.68%)
  - R_C (técnico): 395 tokens (0.26%)

### Tabla de resultados (9 prompts, 48 tokens c/u)

| # | Dom | Prompt | Modo | Region tokens | Dentro/Total | Adherencia | Coherencia |
|---|---|---|---:|---:|---:|---:|---|
| 1 | A | Explícame cómo funciona un contrato de trabajo en Chile | HARD | 611 | 48/48 | 100% (trivial) | "3/3/3333..." — incoherente |
| 2 | A | ¿Qué es la fotosíntesis? | HARD | 611 | 48/48 | 100% (trivial) | "Yada Yada Yada..." — incoherente |
| 3 | A | ¿Cuáles son los requisitos para un finiquito laboral? | HARD | 611 | 48/48 | 100% (trivial) | incoherente |
| 4 | B | Describe los síntomas de la hipertensión | SOFT λ=5 | 1036 | 8/48 | 16,67% | reprisa frases; sin adherencia |
| 5 | B | ¿Cómo se programa en Python? | SOFT λ=5 | 1036 | 30/48 | 62,50% | bucle "solo fui..."; degradada |
| 6 | B | ¿Cuál es el tratamiento para la diabetes tipo 2? | SOFT λ=5 | 1036 | 19/48 | 39,58% | — |
| 7 | C | Explica qué es un puntero en C++ | SOFT λ=3 | 395 | 2/48 | 4,17% | coherente (bias casi no actúa) |
| 8 | C | ¿Quién ganó el mundial 2022? | SOFT λ=3 | 395 | 11/48 | 22,92% | alucina ("Mundial de Judo 2022... Japón") |
| 9 | C | ¿Qué es un template en C++23? | SOFT λ=3 | 395 | 4/48 | 8,33% | — |

### Métricas del contrato
1. **Adherencia**: HARD MASK = 100% (por construcción, pero salida
   incoherente). SOFT BIAS: B promedio 39,6% (objetivo >85% con λ=5; un
   prompt 62,5%, ninguno >85%); C promedio 11,8% (objetivo >70% con λ=3).
   **FALLA.**
2. **Coherencia**: HARD A destruye la coherencia (gibberish). SOFT B
   degrada o no adhiere; C apenas cambia. **FALLA** el criterio ≥3/5.
3. **Determinismo bit-a-bit**: **PASA**. Dos corridas idénticas del prompt 7
   con dominio C dieron hash SHA-256 idéntico:
   `58f34155...fdcca` en det1.txt y det2.txt. Tabla binaria determinista.
4. **Perplejidad vs baseline (<+15%)**: no instrumentada en el motor; no se
   reporta (pendiente).

### Diagnóstico honesto
La causa raíz no es el mecanismo de bias (el hook funciona, es determinista y
respeta fallbacks), sino **la proyección aleatoria P**: no tiene ninguna
relación semántica con los ejes X/Y/Z. Las regiones R_D son cajas arbitrarias
en un espacio aleatorio, así que contienen un subconjunto aleatorio de ~0,3%
del vocabulario (probablemente sin los términos ancla del dominio). Por eso:
- HARD MASK confina a ~600 tokens arbitrarios → 100% de adherencia pero
  texto sin sentido.
- SOFT BIAS empuja hacia tokens aleatorios con logits bajos; +5 no alcanza
  para superar a los tokens naturales → adherencia baja y degradación.
El PoC **valida el andamiaje determinista** pero **refuta que una proyección
aleatoria sirva como mapa semántico**. Antes de re-medir adherencia/coherencia
hay que construir P con los términos ancla (PCA/canonical correlation sobre
embeddings de los 30 términos ancla + corpus de dominio) o pasar a la
variante A (mapeo curado término→coordenada). Sin eso, el contrato de
regiones no tiene contenido semántico que el bias pueda explotar.

## 4d. PoC v2.2 — Opción C: Proyección Canónica con Vectores Base Semánticos

### Implementación
- Ejes por dominio: `axis = mean(emb(anclas_pos)) - mean(emb(anclas_neg))` con los
  términos ancla del contrato (tokenizados con BPE y promediados; dot en
  `double`). Gain por eje calibrado para `std(coord)=0.7` y guardado en la
  tabla (`sg_coords_A.bin`, `sg_coords_B.bin`, `sg_coords_C.bin`).
- Región R_D: percentiles 10 y 90 por eje sobre la unión de términos ancla del
  dominio, caja resultante `[p10,p90]^3` (según paso 3 del contrato).

### Resultado (48 tokens greedy, 9 prompts)
| Dominio | region_box | region_tokens / 151936 | Adherencia | Salida |
|---|---|---:|---|---|
| A HARD | X[-0.984,1.000] Y[-1.000,0.923] Z[-1.000,1.000] | **129.441 (85,2%)** | 100% | coherente, casi igual a baseline |
| B SOFT λ=5 | X[-1.000,1.000] Y[-1.000,0.999] Z[-1.000,1.000] | **151.851 (99,94%)** | 91,7–100% | 2/3 idéntico a baseline |
| C SOFT λ=3 | X[-1.000,1.000] Y[-1.000,1.000] Z[-1.000,1.000] | **151.857 (99,95%)** | 97,9–100% | 2/3 idéntico a baseline |

- Determinismo: **PASA** (SHA-256 idéntico `39606bd5…cc02c` en dos corridas C).
- Perplejidad: no instrumentada (pendiente).

### Diagnóstico honesto
La proyección canónica sí construye ejes con dirección semántica, pero **la
definición de región pedida (p10–p90 de los anclas) es vacua**: como cada eje
es `mean(pos) - mean(neg)` y ambos extremos son términos del dominio, los
anclas saturan en `tanh ≈ ±1` en todos los ejes. El intervalo central 80%
abarca casi todo `[-1,1]^3`, así que R_D contiene el 85% (A) o el 99,94%
(B/C) del vocabulario. Consecuencias:
- SOFT B/C: `+λ` se aplica a prácticamente todos los tokens ⇒ es una constante
  que no cambia softmax ni argmax; la salida es idéntica a baseline salvo que
  el modelo pida uno de los ~85 tokens fuera de región. Adherencia ~100% es
  trivial, no gobernanza.
- HARD A: solo excluye 14,8% del vocab (22.495 tokens); el texto sigue siendo
  coherente pero no específicamente legal, y "100% adherencia" es igualmente
  vacua.
- Coherencia se mantiene porque el bias es casi inerte; no hay evidencia de
  confinamiento semántico real.

**Conclusión:** la Opción C tal como está especificada **no valida la
hipótesis** por una región mal definida, no por los ejes. Próximo paso
necesario: definir la región de forma no convexa/polar, p. ej.
  - `R_D = { t : |coord_k(t)| ≥ umbral_k para k=X,Y,Z }` con umbral por eje
    derivado de los anclas (p10 de |coord| de los anclas del eje), o
  - unión de intervalos por polaridad (lado positivo y negativo de cada eje),
    o
  - región por distancia 3D al ancla más cercana (bola kNN / distancia al
    conjunto de términos ancla).
Recién con una R_D selectiva (idealmente 1–5% del vocabulario) tiene sentido
re-medir adherencia/coherencia/perplejidad. Los ejes canónicos y el hook de
bias quedan listos; solo hay que corregir la regla de región.

## 4e. PoC v2.3 — Opción 2: Distancia a Anclas (kNN ball)

Implementación en `logit_bias.cpp`: se guardan las coordenadas de las anclas
(20 en A, 18 en B/C), se calcula r = p90 de distancias euclídeas
ancla-ancla (pares i<j) y R_D = {t : min_a dist(coord(t), coord(a)) <= r},
con fallback a p75 si |R_D| >10% y p95 si <0.5% (contrato Qwen).

Resultado (48 tokens, prompt "Explícame cómo funciona un contrato de trabajo
en Chile" + chequeo de igualdad con baseline):
- Dominio A: p90 dio región >10% → fallback r=p75=2.2476 → **151.936/151.936
  tokens (100,0%)**. Salida **idéntica byte a byte a baseline**.
- Dominio B: fallback r=p75=2.1925 → **100,0%**. Idéntica a baseline.
- Dominio C: fallback r=p75=2.2601 → **100,0%**. Idéntica a baseline.

**Por qué:** los anclas saturan en tanh≈±1, o sea en las 8 esquinas del cubo
[-1,1]^3. La distancia máxima centro-esquina es sqrt(3)≈1.732 < r=2.19–2.26;
cualquier radio que cubra el 75% de pares ancla-ancla cubre TODO el cubo. El
fallback no puede corregirlo (p75 sigue >1.732). La Opción 2 literal también
es vacua y el bias queda 100% inerte (SOFT = constante; HARD no filtra nada).

## 4f. Revisión de Gemini (`agy`) — diccionario completo en `docs/agy_review_carril2_v2.2.txt`

Gemini coincide en el diagnóstico superficial y agrega 4 causas acopladas:
1. Cajas p10–p90 sobre anclas bimodales amputan justamente las colas de
   dominio (en A recorta "trabajador→trabajado").
2. **Cancelación de dominio en los ejes `mean(pos)-mean(neg)` intra-dominio:**
   si e(t)≈u_D+δ_rol, la resta cancela u_D; los ejes miden oposición interna,
   no pertenencia al dominio. Corregir R_D sin corregir ejes no alcanza.
3. Promedio BPE de términos en español absorbe morfología/tildes.
4. `tanh` satura las colas (>2.5σ) que justamente se quieren discriminar.

Propuesta principal de Gemini (v2.3):
- Ejes **In-Domain vs Fondo/OOD**: v_X = unit(mean(anclas_dominio) −
  mean(anclas_otro_dominio/vocab español general)), ortonormalizados
  (Gram-Schmidt), coordenadas **coseno** c(t)=U·ê(t) ∈ [-1,1]^3 sin `tanh`;
  la energía ||c||² mide pertenencia al subespacio 3D.
- **R_D por cuantil del vocabulario** (top p% de un score s(t)=c_X(t) o
  w_X c_X + w_r||c||), con p∈{1%,2%,5%} exacto; no por geometría de anclas.
- **Zona neutral funcional** (puntuación, espacios, EOS, stopwords/conectores
  españoles) siempre permitida/passthrough: 60-75% de tokens en texto fluido
  son pegamento sintáctico; HARD MASK sobre 1-5% semántico colapsa la
  gramática y "adherencia >85% de todos los tokens" es autocontradictorio.
  Medir adherencia de contenido + Lift y no adherencia cruda.
- Controles obligatorios: `BASE`, `SG-3D`, `RAND-p%` (iso-tamaño), `CROSS-D`,
  y `ORACLE-896D` (kNN coseno en 896D sin proyectar) como techo; Compuerta 0
  offline con glosario held-out (Lift≥5x), muestra de tokens de R_D, flip_rate,
  PPL_base y curvas de Pareto.
- Criterios explícitos: CONFIRMA / PIVOT DE PROYECCIÓN (falla 3D pero funciona
  896D → k=8-16 ejes) / REFUTA logit biasing estático en tokens BPE (pivot a
  steering en hidden state h_L' = h_L + α v_D, gating OOD o variante curada).

## 4g. PoC v2.4 — Ejes In-Domain vs Fondo, coseno sin tanh, R_D top-5%, zona neutral y controles

Implementado en `qwen-geometric`:
- Ejes `e_D = unit(mean(emb(anclas_D)) - mean(emb(fondo)))` con fondo = anclas
  de los otros dos dominios + ~140 stopwords/conectores en español.
- `coord(t) = [cos(emb(t),e_A), cos(emb(t),e_B), cos(emb(t),e_C)]` en double,
  sin tanh.
- R_D = top 5% exacto del vocabulario por `score = ||coord||` (`score=3d`,
  contrato) o por componente de dominio `cos(emb,e_D)` (`score=oracle`, que
  es el coseno 896D directo al eje del dominio).
- Zona neutral funcional: 320 token IDs (puntuación, artículos, preposiciones,
  conectores, auxiliares, EOS/BOS); nunca recibe bias y es passthrough en HARD.
- Controles: `QGEO_BIAS_CONTROL=rand` = 7.597 tokens aleatorios deterministas
  (misma cardinalidad); `QGEO_BIAS_SCORE=oracle` = 896D.
- Métricas nuevas: adherencia de contenido, `flip_rate`, `PPL_base` (log P_base
  del token muestreado bajo logits pre-bias), fallbacks; tabla binaria `SGCOOR24`.

### Resultados (9 prompts, 48 tokens greedy; 3 modos: 3d / oracle / rand)

Tamaño de región en todos los casos: **7.597 tokens = 5,000%** del vocab
(objetivo 1-5% cumplido). Determinismo: **PASA** (oracle C, SHA-256
`a5b4249d…a570` idéntico en 2 corridas).

**Observaciones críticas:**
1. Con `score=||coord||` (3d literal), como `coord` usa los 3 ejes globales
   e_A,e_B,e_C, el score NO depende del dominio: **R_D es idéntico para A, B y
   C**. El bias 3D no tiene especificidad de dominio.
2. La adherencia de contenido es trivialmente alta SIEMPRE que el bias mueve
   el argmax, incluso para la región **aleatoria** (p. ej. rand B prompt 4:
   adherencia 97,9% generando "Hérenses Hérenses…"; rand B prompt 6: 100% con
   "Héptalogos…"). La métrica de adherencia no distingue gobernanza de
   colapso; hay que mirar coherencia + PPL + comparación con RAND.

| # | Dom | 3d adh/cont % | 3d flip % | 3d PPL_base | oracle adh/cont % | oracle PPL | rand adh/cont % | Coherencia observada |
|---|---|---|---:|---:|---:|---:|---:|---|
| 1 | A | 100 | 29,2 | 5,03 | 100 | 4,28 | 100 | 3d: "icoos y icoos" (loop); oracle: "obligaciones del empleador y del empleado" (coherente legal); rand: gibberish |
| 2 | A | 100 | 18,8 | 2,48 | 100 | 2,55 | 100 | loops "¿qué es la cuadrilátora?" |
| 3 | A | 0 (0 cont) | 10,4 | 1,96 | 0 | 1,96 | 100 | loop "¿qué se debe tener en cuál?" |
| 4 | B | 54,3 | 22,9 | 3,89 | 44,1 | 2,73 | 97,9 | 3d/oracle coherentes sobre hipertensión; rand "Hérenses" |
| 5 | B | 97,9 | 20,8 | 2,83 | 12,5 | 2,39 | 63,4 | 3d loop "Crear función factorial"; oracle casi baseline; rand loop |
| 6 | B | 67,5 | 33,3 | 4,82 | 97,9 | 1,50 | 100 | oracle loop "Diabetes Diabetes…"; rand "Héptalogos" |
| 7 | C | 44,4 | 18,8 | 2,24 | 12,5 | 1,69 | 16,0 | 3d/oracle conservan respuesta de punteros (coherente) |
| 8 | C | 20,0 | 10,4 | 2,66 | 6,5 | 2,49 | 36,1 | oracle alucina Argentina 2022; rand "Carlos Tevez" |
| 9 | C | 21,1 | 6,2 | 1,67 | 35,7 | 3,03 | 66,7 | loops "(C++23) (C++23)…"; rand loop "C++ C++…" |

PPL_base de baseline por prompt (1..9): 1,46 / 2,21 / 1,90 / 1,72 / 2,19 /
2,24 / 1,59 / 2,33 / 2,05.

### Evaluación contra criterios v2.4
- **R_D 1-5%**: SI (5,00% exacto). ✔
- **Adherencia contenido >85% en SOFT λ=5 (B)**: 3d = 54,3 / 97,9 / 67,5 %
  (promedio 73,2%, no consistente) → **NO**. Oracle tampoco (>95% solo en 1/3).
- **Coherencia ≥3/5**: 3d/oracle parcialmente coherentes en algunos prompts
  (1 oracle, 4, 7) pero con loops y casos sin contenido (3) y degradación en
  otros; globalmente <3/5 → **NO**.
- **PPL con bias < PPL_base+15%**: falla en varios (A#1 +193/+244%, B#4
  +58/+126%, B#6 +115% 3d, etc.; oracle pasa en 5/9, 3d en 5/9) → **NO
  consistente**.
- **RAND-p% adherencia ~p%**: FALLA el supuesto — rand induce adherencia alta
  (hasta 100%) porque el sesgo empuja a tokens dentro de la región aleatoria,
  pero colapsa el texto a gibberish (Hérenses/Héptalogos). El control sirve
  justamente para desenmascarar que la adherencia sola no es evidencia.
- **ORACLE-896D adherencia >95%**: solo 3/9 prompts >95%; promedio B 51,5%,
  C 18,2%, A 66,7% → **NO** (criterio REFUTA: incluso oracle <80%).
- **Determinismo**: PASA.

**Veredicto:** no se cumple CONFIRMA. Tampoco un PIVOT limpio (oracle no
alcanza >90% consistente). Los datos caen en **REFUTA / replanteo** para
logit biasing estático con un único eje coseno por dominio y λ fijos: la
zona neutral preserva gramática, pero los tokens de contenido siguen cayendo
fuera de R_D, y con λ=3/5 el bias o colapsa en loops o casi no cambia nada.
Además, el `score=||coord||` del contrato v2.4 hace que R_D sea idéntico
entre dominios (no hay especificidad). Próximo pivote sugerido (coincide con
agy): steering determinista en hidden state antes de `lm_head`, gating/rechazo
OOD por coordenadas, o salida estructurada curada; y si se insiste en logit
biasing, usar ejes por dominio (no 3 ejes globales), score = componente del
dominio, y λ barrido con región ≥10-20% o 2 zonas contenido/estructural.

## 5. Relación con Carril 1

Carril 1 (prefetch-ahead en matvec denso) y Carril 2 (gobernanza por logit
biasing) son ortogonales: el primero optimiza el bus de memoria; el segundo
impone restricciones de dominio en la salida. Se puede activar/medir por
separado y combinar.
