# Calidad de la fóvea dinámica (Diamante) — 18 Dic 2026

Simulación exacta en el oráculo PyTorch del 0.5B (`qwen05_affine`, crystal
`diamond.bin` real de 24 capas): por token y capa se proyecta `h_mlp` centrado
en los 3 ejes V3, se normaliza r, se puntúa `p3·r` y se conservan top-k
neuronas de `INTER=4864` (máscara sobre `silu(gate)*up` antes de `down_proj`).

Corpus ES técnico, ventana 512 tokens, PPL segunda mitad (embedding int4 del
artefacto; baseline 37.3643 coincide con el PPL del artefacto, valida harness):

| Ratio neuronas activas | PPL | Δ vs 100% |
|---|---:|---:|
| 100% (baseline) | 37,364 | — |
| 90% top-k dinámico | **73,624** | **+97,0%** |
| 75% top-k dinámico | **283,192** | **+657,7%** |
| 50% top-k dinámico | **16.475,0** | **+43.994%** |

Conclusión: la fóvea dinámica **no preserva calidad** en este modelo/corpus:
al 90% ya duplica la PPL. No justifica kernel de bloques contiguos. Se cierra
la línea de fóvea/Diamante training-free (coherente con poda estática y con
README/Aquifer²).
