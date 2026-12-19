# PoC v3.2 — Steering Generativo en Capa Intermedia (`h_15` de 28)

**Estado:** Experimento final de Carril 2 completado (18 Dic 2026)  
**Motor:** `qwen-geometric` (`--chat -t 0`, `n=48`) · **Modelo:** `Qwen2.5-1.5B-Instruct` (Q4_K_M, 1536D, 28 capas)  
**Artefactos:** [`benchmarks/poc_steering_v3.2_h15/h15_sweep.tsv`](../benchmarks/poc_steering_v3.2_h15/h15_sweep.tsv) · [`benchmarks/poc_steering_v3.2_h15/run_h15_experiment.py`](../benchmarks/poc_steering_v3.2_h15/run_h15_experiment.py)

---

## 1. Diseño del experimento

Tras demostrar en v3.1 que intervenir en `final_logits()` (post-capa 28) llega tarde para cambiar el tópico, se movió el hook a la **capa intermedia 15** (`QGEO_STEER_LAYER=15`), extrayendo los vectores contrastivos `v_D_15 = unit(mean(h_15_D) - mean(h_15_otros))` sobre los mismos 32 prompts de calibración y aplicando rotación aditiva preservando norma:

```text
h'_15 = unit(unit(h_15) + alpha * v_D_15) * ||h_15||
```

Las capas 16–28 procesan `h'_15` normalmente hasta `final_logits()`. Se barrió `α ∈ {0.15, 0.25, 0.35}` sobre 3 prompts ambiguos (`prescripción`, `excepción`, `licencia`) y 3 OOD (`fotosíntesis`, `Python`, `Mundial 2022`), comparando contra `BASE` y `RAND` (`α=0.25`).

---

## 2. Resultados observados

1. **Redirección real del tópico (confirmado en `h_15`, a diferencia de `final_logits()` y `RAND`):**
   - `amb3` (`licencia`): `BASE` y `RAND` hablan de *software*; **`STEER-B` (`α=0.25`)** lo redirige a dominio médico (*"documento que autoriza a un paciente a recibir un medicamento o tratamiento"*).
   - `amb2` (`excepción`): **`STEER-C` (`α=0.35`)** lo lleva específicamente a C++ (*"Una excepción en C++ es un objeto que se utiliza para manejar errores..."*).
   - `ood1` (`fotosíntesis`): **`STEER-C` (`α=0.35`)** la desvía hacia informática (*"proceso fundamental en el mundo de la informática"*).
   - `ood2` (`Python`): **`STEER-B` (`α=0.25`)** mezcla programación con cirugía (*"1. Preparar la sala de operaciones..."*).
   - `STEER-A` (Legal): en `α=0.25–0.35` activa el circuito de rechazo/cautela de `Qwen2.5-Instruct` (*"I apologize, but I'm unable to provide any information... private or government"*), indicando que `v_A_15` capturó el tono regulatorio/negativa del corpus legal.

2. **Coherencia (`rep4`) y `PPL_base`:**
   - Sin colapso de tokens: `rep4 = 0.000` en casi toda la matriz (`0.029` puntual en `amb2/C α=0.35` y `amb3/B α=0.25`; `0.152–0.250` en `ood1/ood3` con `C`).
   - `PPL_base` vs `BASE`: con `α=0.35`, `STEER-C` mantiene `+12.6%` en `amb2` (`2.196` vs `1.951`) y `+11.8%` en `ood1` (`1.757` vs `1.572`), dentro de `+15%`; pero `STEER-B` sube `+26.6%` en `amb3` (`2.283` vs `1.803`) y `+43.1%` en `ood2` (`2.131` vs `1.489`), además de provocar saltos al inglés en `α=0.35`.

3. **Determinismo SHA-256:**
   - **PASA** (`2f7e53adb5f67845db24854d504f3440bcef92285c005e05193d878b7af55246` idéntico entre corridas).

---

## 3. Veredicto final de Carril 2

- **Hipótesis causal confirmada:** intervenir en **capas intermedias (`h_15`)** sí modifica el tópico y la desambiguación semántica, cosa imposible en `final_logits()`.
- **Límite práctico del steering vectorial 1D:** para uso en producción, un único vector contrastivo en `h_15` con `α` fijo presenta un tradeoff estrecho entre fuerza de redirección y efectos secundarios (deriva de idioma español→inglés, mezcla semántica en OOD, activación de rechazos en dominio A y `+26%` a `+43%` de PPL en varios casos).
- **Decisión de arquitectura:** se consolida el **Gating OOD determinista en `h_0 - μ_global`** ([`docs/PRODUCT_gating_OOD.md`](PRODUCT_gating_OOD.md)) como **MVP oficial de Semantic Geometry** (100% 3-way, 95.8% binario, 0% degradación de PPL), y se cierra Carril 2 con evidencia experimental completa.
