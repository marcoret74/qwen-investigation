# Aquifer — Diamante contiguo por poda estática de neuronas MLP (18 Dic 2026)

Experimento **fuera de `aquifer`** (no se modificó el repo): prototipo de
"prefijo contiguo" para el Modo Diamante. Se permutan grupos completos de 32
neuronas intermedias del MLP por score y se conservan los primeros `G_act`
grupos como prefijo, reduciendo `INTER` del artefacto (gate/up = filas;
down_proj = grupos de 32 columnas). No se recuantiza: se reordenan exactamente
pesos int4 affine, escalas y mínimos. `G_act` múltiplo de 2 (64 neuronas) para
mantener bloques de 64 columnas en `down_proj`.

Validación de construcción: permutar el 100% de los grupos reproduce el PPL y
los tokens greedy del artefacto original (qwen05: ES 34,8455 vs 34,8454;
EN 4,8693 vs 4,8693; tokens idénticos).

## qwen05_affine (0.5B, INTER=4864, G=152 grupos de 32; embed bf16 fijo)
PPL en ventana 512 tokens (oráculo PyTorch con pesos del artefacto):

| Variante | Grupos act. % neuronas | PPL ES | PPL EN | Δ ES | Δ EN |
|---|---:|---:|---:|---:|---:|
| original | 100% | 34,845 | 4,869 | — | — |
| perm100 (control) | 100% | 34,846 | 4,869 | +0,0% | 0,0% |
| prune 99% energy | 150/152 = 98,7% | 36,320 | 7,051 | +4,2% | +44,8% |
| prune 99% random | 98,7% | 36,318 | 6,003 | +4,2% | +23,3% |
| prune 99% pca | 98,7% | 36,594 | 6,007 | +5,0% | +23,4% |
| prune 99% down | 98,7% | 36,486 | 8,720 | +4,7% | +79,1% |
| prune 97% energy | 148/152 = 97,4% | 37,307 | 7,031 | +7,1% | +44,4% |
| prune 95% energy | 144/152 = 94,7% | 43,860 | 11,840 | +25,9% | +143,2% |
| prune 90% energy | 136/152 = 89,5% | 62,782 | 15,669 | +80,2% | +221,8% |

## coder15_affine (1.5B, INTER=8960, G=280; embed bf16 fijo)
| Variante | Grupos act. % neuronas | PPL ES | PPL EN | Δ ES | Δ EN |
|---|---:|---:|---:|---:|---:|
| original | 100% | 28,654 | 1,567 | — | — |
| prune 90% energy | 252/280 = 90,0% | 39,360 | 4,413 | +37,4% | +181,6% |

## Velocidad (qwen05, decode puro 24 pasos, 4 hilos, `--mem-policy auto`, A/B intercalado)
| Artefacto | decode 24 pasos (mediana) | vs original |
|---|---:|---:|
| original | 522,7 ms | — |
| perm100 (control) | 520,8 ms | −0,4% (ruido) |
| prune 90% energy | 485,1 ms | **−7,2%** |

El prefijo contiguo **sí acelera** (~7% decode al saltar ~10,5% de neuronas MLP),
pero la calidad se degrada muchísimo: incluso podar 1,3% de neuronas (2 grupos
de 32 por capa) sube PPL ES ~4% y PPL EN 23–79%. La permutación total conserva
resultados exactos, así que el problema es la poda en sí, no el reordenamiento.

## Conclusión
- **No adoptar Diamante estático contiguo**: el techo de velocidad (~7% al 90%)
  no compensa la pérdida de calidad; a 99% ya hay daño y el ahorro sería ~0,8%.
- Los scores probados (energy gate·up·down, down-only, PCA, random) se comportan
  parecido: la red quantizada de 0.5B–1.5B no tiene holgura para podar grupos
  de 32 sin recuperación/ajuste.
- Confirma la advertencia de README/Aquifer² y cierra la línea de poda/Diamante
  estático training-free. Si se quisiera seguir, requeriría fine-tuning de
  recuperación o destilación (fuera del alcance del packer).

## Reproducible
- `benchmarks/aquifer_diamond/build_pruned_artifact.py`
- `benchmarks/aquifer_diamond/ppl_pruned.py` (qwen05) y `ppl_pruned_c15.py` (coder15)
