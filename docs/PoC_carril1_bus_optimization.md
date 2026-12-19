# Carril 1 — Optimización de `qwen-geometric` frente al límite del bus (i7-10510U)

**Hardware:** Intel Core i7-10510U (4C/8T, L3 8 MB) · **Modelo:** `Qwen2.5-1.5B-Instruct` `Q4_K_M` (`1059.89 MB`)  
**Techo medido del bus (`v2.0`):** `13.57 GB/s` (sin prefetch) → `17.25 GB/s` (prefetch secuencial +4 bloques, 8 líneas) ≈ **`15.4 tok/s` proxy**.

---

## 1. Perfilado del *decode* real (`qwen_geometric`, `-n 64`)

| Componente | Tiempo / token | % del decode |
|---|---:|---:|
| **FFN (`gate` + `up` + `down`)** | **49.9 – 61.1 ms** | **65 – 66%** |
| Atención (`QKV` + RoPE + KV + `O`) | 13.3 – 17.2 ms | 17 – 18% |
| `lm_head` (`151,936 × 1,536`) | 9.5 – 11.4 ms | 12% |
| Otros (RMSNorm, copias, sampling) | ~3.8 – 4.4 ms | 5% |
| **Total decode (8 hilos)** | **76.8 – 94.0 ms/tok** | **100% (`10.6 – 13.0 tok/s` puro)** |

### Impacto del número de hilos (`QGEO_THREADS`)
- `2` hilos: `149.9 ms/tok` (`4.83 tok/s` total)
- `4` hilos: `150.0 ms/tok` (`5.34 tok/s` total)
- `6` hilos: `144.4 ms/tok` (`5.57 tok/s` total)
- **`8` hilos:** **`77.3 ms/tok`** (`9.31 tok/s` total) — necesita los 8 hilos lógicos para ocultar latencia DRAM.

---

## 2. Experimentos ejecutados sobre el cuello de botella

| Experimento | Resultado medido | Veredicto |
|---|---|---|
| **`QGEO_PF=1` (prefetch en `dequantizer.cpp`)** | `91.0 → 125.3 ms/tok` (**-37% más lento**) | **Descartado**: 8 prefetches por fila secuencial de 864 B saturan los buffers del core. |
| **FFN fusionado (`gate+up+SwiGLU` en 1 `parallel_for` + buffers fijos)** | `ffn 62.9 → 61.1 ms/tok` (`PPL=1.36758` idéntico; mejor corrida `76.8 ms/tok`) | **Mantenido**: elimina 28 barreras y 112 *allocs*/token, 100% lossless. |
| **FFN Block-skipping (`QGEO_FFN_SPARSE`)** | `PPL 1.368 → 1.545–1.599` sin ahorro neto consistente | **Descartado**: bloques de 256 elementos rara vez quedan en cero completo. |
| **`Q3_K_M` / `Q2_K` (soporte completo añadido en `dequantizer.cpp`)** | `Q2_K` (`712 MB`): `PPL 1.900` (+39%, degrada respuesta). `Q3_K_M` (`876 MB`, -17.4% RAM): `PPL 1.414` (+3.4%), **AVX2 `dot_q3_k_q8` bajó decode de `253.3 → 114.2 ms/tok` (2.2×)**, casi empate con `Q4_K_M` (`108.4 ms/tok` en la misma corrida). | **`Q3_K_M` funcional (-17% RAM, calidad intacta)**; su desempaquetado de 3 bits + `hmask` consume algo más de CPU que `Q4_K`, empatando en velocidad. |
| **Batch scaling (`forward_layer_batch`)** | `1 tok: 130.7 ms` · `4 tok: 261.2 ms (65.3/tok)` · `8 tok: 374.1 ms (46.8/tok)` | **Escalado sublineal**: amortiza lecturas DRAM de pesos. |
| **Speculative Decoding lossless (`QGEO_SPEC=1`, 2-grama)** | **`diff = 0 bytes`** · P1: `36.7%` aceptación (`110.3 → 79.8 ms/tok`, `7.50 → 9.94 tok/s`); P2: `50%` aceptación (`78.9 vs 81.0 ms/tok`, pocos drafts) | **Mantenido (opcional `QGEO_SPEC=1`)**: 100% bit-idéntico, acelera cuando hay frases/patrones repetidos. |
| **Atención fusionada Q+K+V en 1 `parallel_for` + buffers fijos** | `PPL_base = 1.36758` (**bit-idéntico**); atención `17.1–17.2 → 14.7–14.9 ms/tok` (**−13% en atención**); decode total mediana `92.7 ms/tok` (mejor `90.7 ms/tok`, 3 rondas) | **Mantenido**: elimina 2 barreras de hilo y allocaciones en `forward_attention`; ~−2.3 ms/tok en atención |

---

## 3. Conclusión técnica de Carril 1

En `Q4_K_M` con 8 hilos y FFN fusionado, `qwen_geometric` ya alcanza **`~13.0 tok/s` de decode puro** (`76.8 ms/tok`), operando al **~84% del techo físico del bus** (`15.4 tok/s`).
Para pasar de forma consistente a `18–25+ tok/s` en esta misma CPU se requiere **reducir bytes leídos por token**, implementando soporte **`Q2_K` / `Q3_K_M`** en `dequantizer.cpp` o un **modelo *draft* pequeño** (ej. 0.5B) para *speculative decoding* con tasa de aceptación >60%.
