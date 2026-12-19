> **Estado actual (18 Dic 2026):** ver [`docs/ESTADO_MINIMOS_RECURSOS.md`](docs/ESTADO_MINIMOS_RECURSOS.md) — Q4_K_M + `QGEO_TIE_EMBED=1` (~993 MB RSS), Fase A/B de prefill, caché exacta/prefijo KV, benchmark 50 hechos y lista de lo refutado. El resto de este README es histórico de Fase 1.

# Semantic Geometry v1.2 — Fase 1 honesta

Proyecto consolidado en `qwen-investigation` con las correcciones de la auditoría
a la v1.1 de Qwen.

## Correcciones respecto de v1.1

1. **`buildFromCooccurrence` con frecuencias reales y deterministas**: matriz
   plana de conteos + orden por (frecuencia desc, id asc). Elimina duplicados
   y la dependencia del orden de inserción.
2. **Prefetch de subcubo completo configurable** (8 / 64 líneas), no una sola
   línea. Prefetch causal de los vecinos predichos para el siguiente token.
3. **Benchmark no circular y anti-DCE**:
   - Secuencia sintética con estructura (clusters de 8, 80% intra-cluster).
   - Tabla construida **solo** con el 80% de entrenamiento; patrón de acceso =
   20% de prueba (no se genera desde la tabla).
   - Se reporta la **tasa de acierto del Vidente** en test.
   - `volatile` sink + checksum impreso para impedir que GCC elimine el bucle.
   - Warm-up real, 5 runs, mediana, orden alternado, **control aleatorio**.
4. **Lookup**: ventana configurable ±200, `reserve`/`shrink_to_fit`, y nota
   explícita de que Morton no preserva distancia euclidiana.
5. Typo de `cout` eliminado.

## Compilar

```bash
cmake -S . -B build
cmake --build build -j
```

## Ejecutar

```bash
./build/semantic_cube_v1.2
# o con otro numero de subcubos (ej. 256 para working set mas chico)
./build/semantic_cube_v1.2 256
```

## Medir con perf

```bash
./scripts/run_with_perf.sh
```

## v1.3 — Prefetch causal con arena > L3 (resultado honesto)

Hardware detectado: Intel Core i7-10510U (L1d 32 KB, L2 256 KB, **L3 8 MB**).

Cambios de v1.3 sobre v1.2:
- Arena de **16 MB** (`4096` subcubos de 4 KB) > L3. Clusters de 8 subcubos
  dispersos en memoria (permutación determinista) para que el hardware
  prefetcher secuencial no regale el trabajo.
- Secuencia con transición dominante por subcubo (80% anillo intra-cluster,
  20% salto aleatorio) → **Vidente top-1 acierta 80,12% en test**.
- **Prefetch causal real**: durante el token `t` se prefetchea solo el top-k
  predicho para `t+1` (64 líneas = subcubo completo), y se consume en la
  iteración siguiente. El cómputo denso por token (matvec 16x128) solapa la
  latencia, como en un transformer.
- Benchmark **intercalado round-robin** (9 rondas, orden alternado) para
  cancelar deriva térmica/frequency scaling; mediana y mínimo.
- Controles aleatorios con el mismo `k` (misma cantidad de prefetches).
- Checksums idénticos entre todos los modos (anti-DCE verificado).

Resultado (3000 tokens de test, 9 rondas):

| Configuración | Mediana | Mín | Mejora vs base (med/min) |
|---|---:|---:|---:|
| SIN prefetch | 6689 us | 6542 us | — |
| Vidente top-1 | 7122 us | 6810 us | -6,47% / -4,10% |
| Vidente top-2 | 7268 us | 7225 us | -8,66% / -10,44% |
| Vidente top-4 | 8036 us | 7774 us | -20,14% / -18,83% |
| Control aleatorio top-1 | 7185 us | 6990 us | -7,42% / -6,85% |
| Control aleatorio top-4 | 8756 us | 8285 us | -30,90% / -26,64% |

**Conclusión:** con 80% de acierto del Vidente, el prefetch causal **no
mejora** el tiempo; el costo de las instrucciones `prefetch` (64 por subcubo)
supera la latencia ahorrada en este modelo de carga. El control aleatorio
pierde más que el Vidente (consistente con que el costo es proporcional a los
prefetches útiles), pero el balance neto es negativo. Para que el prefetch
pague haría falta un workload donde la memoria domine realmente sobre el
cómputo (pesos fuera de L3/RAM, consumo de varios subcubos por token, o
prefetch con menos líneas / más lejanía temporal).

## v1.4 — Mapa de regímenes del prefetch

Barrido sistemático (mediana de 7 rondas intercaladas, 2000 tokens de test,
checksums idénticos verificados en todos los modos):

- **Arenas**: 16 MB (4096), 64 MB (16384), 256 MB (65536 subcubos).
- **Carga densa por token**: ninguna (memory-bound puro), ligera (matvec
  4×64 ≈ 0,17 µs), pesada (matvec 16×128 ≈ 1,28 µs).
- **Prefetch Vidente**: cadena depth 1/2, 64 vs 8 líneas; control aleatorio.

Resultados (mejora vs SIN prefetch; positivo = más rápido):

| Arena | Carga | Vidente d1 64L | Vidente d1 8L | Vidente d2 64L | Aleatorio 64L |
|---|---|---:|---:|---:|---:|
| 16 MB | sin cómputo | -8,98% | +1,15% | -6,92% | -11,94% |
| 16 MB | ligera | -2,12% | +1,94% | -8,48% | -14,03% |
| 16 MB | pesada | -1,85% | +0,50% | -3,97% | -6,49% |
| 64 MB | sin cómputo | -10,48% | -4,78% | -19,19% | -20,97% |
| 64 MB | ligera | -3,12% | +3,30% | -11,20% | -16,49% |
| 64 MB | pesada | -3,64% | +2,02% | -6,02% | -8,30% |
| 256 MB | sin cómputo | -13,54% | -1,89% | -13,42% | -18,27% |
| 256 MB | ligera | -6,38% | +4,65% | -5,18% | -16,17% |
| 256 MB | pesada | -4,37% | 0,00% | -10,96% | -14,91% |

**Conclusiones del barrido:**
1. Prefetchear el subcubo completo (64 líneas) **empeora siempre** (-2% a
   -14%): el costo de 64 `prefetch` y la presión sobre buffers de llenado/MSHR
   supera la latencia ahorrada, incluso con arena de 256 MB > L3 y arena
   memory-bound.
2. Prefetchear solo 8 líneas de la predicción top-1 es el único punto con
   ganancia consistente, pero **pequeña (+1% a +4,6%)** y a veces negativa
   (arena 64 MB sin cómputo). Es marginal y sensible a la configuración.
3. Profundidad 2 y el control aleatorio pierden más (-5% a -21%), confirmando
   que el costo crece con los prefetches y que la exactitud del Vidente
   (≈80% top-1 en test) es necesaria pero no suficiente.
4. Coherente con v1.3: en este hardware y modelo de carga el prefetch por
   software no ofrece una ventaja robusta; el mejor caso es un empate técnico
   con +pocos % solo al limitar el prefetch a 8 líneas.

## v2.0 — Pesos GGUF reales (Qwen2.5-1.5B Q4_K_M, 1.04 GiB)

Archivo: `/home/marco/source/repos/qwen-quant-lab/models/qwen15-Q4_K_M.gguf`
(1.117 GB, 272.783 bloques de 4 KB, mmap, leído como `uint64_t` sin
reinterpretar floats). Very por encima de L3 (8 MB). Con warm-up para page
cache (la primera pasada fría daba 0,81 GB/s por I/O de disco).

### A) Lectura secuencial del GGUF completo (token denso)

| Configuración | Mediana | GB/s |
|---|---:|---:|
| sin prefetch software | 82.3 ms | 13,57 GB/s |
| prefetch +1 bloque, 8 líneas | 77.1 ms | 14,49 GB/s |
| prefetch +1 bloque, 64 líneas | 74.7 ms | 14,96 GB/s |
| **prefetch +4 bloques, 8 líneas** | **64.8 ms** | **17,25 GB/s (+27%)** |

Checksums idénticos. Cota proxy: **15,4 tok/s** si cada token leyera el archivo
completo (consistente con el techo ~12–16 GB/s de qwen-quant-lab). El prefetch
software adelantado **sí mejora el ancho de banda real** en lectura secuencial
de pesos en este equipo: 13,57 → 17,25 GB/s.

### B) Acceso disperso causal sobre bloques reales de 4 KB

Vidente top-1 en test: **78,0%** (train 2M tokens, ~7 visitas por bloque).
3000 tokens, 7 rondas intercaladas, checksum idéntico:

| Configuración | Mediana | vs base |
|---|---:|---:|
| SIN prefetch | 1126 µs | — |
| Vidente 1 línea | 1141 µs | -1,33% |
| Vidente 4 líneas | 1102 µs | +2,13% |
| **Vidente 8 líneas** | **1088 µs** | **+3,37%** |
| Vidente 16 líneas | 1311 µs | -16,43% |
| Vidente 64 líneas | 1651 µs | -46,63% |
| Control aleatorio 8 líneas | 1447 µs | -28,51% |

Baseline: ~10,9 GB/s efectivos en bloques dispersos. Coherente con v1.4:
solo 4–8 líneas con predicción top-1 dan una ganancia pequeña (+2–3%); el
bloque completo (64 líneas) destruye el rendimiento (-47%) y el control
aleatorio confirma que el beneficio viene de la predicción.

**Hallazgo relevante:** en lectura secuencial de pesos reales, el prefetch
software a 4 bloques de distancia con 8 líneas da **+27% de ancho de banda**;
en acceso disperso el beneficio es marginal (~+3%). El tamaño de la memoria
(1 GB) no cambia la conclusión de Fase 1: el bus es el límite, y el prefetch
solo ayuda si se limita el número de líneas y se emite con distancia.

## Estructura

```
qwen-investigation/
├── src/semantic_cube_v1.2.cpp
├── src/semantic_cube_v1.3.cpp
├── src/semantic_cube_v1.4.cpp
├── src/semantic_gguf_v2.0.cpp
├── include/
├── scripts/run_with_perf.sh
├── docs/
├── benchmarks/
│   ├── v1.2_run_20261217.txt
│   ├── v1.3_run_20261217.txt
│   ├── v1.4_run_20261217.txt
│   └── v2.0_gguf_run_20261217.txt
├── build/
├── CMakeLists.txt
└── README.md
```
