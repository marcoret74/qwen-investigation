# R-Sparse híbrido (canales exactos + low-rank residual) en 0.5B — 18 Dic 2026

Prototipo: por matriz MLP se conservan exactos los `S%` canales de entrada de
mayor RMS de activación (calibración 256 tokens) y se aproxima el residual de
los canales restantes con SVD ponderado por activación (rango r). Factores
float32; baseline PPL 37,3643 (ES 512 tok). Bytes MLP estimados vs full.

| S exactos | r | Bytes MLP | PPL | Δ vs baseline |
|---:|---:|---:|---:|---:|
| 90% | 64 | 95,5% | 38,69 | **+3,6%** |
| 80% | 128 | 91,6% | 44,40 | +18,8% |
| 80% | 96 | 88,7% | 52,23 | +39,8% |
| 70% | 192 | 88,5% | 50,48 | +35,1% |
| 50% | 192 | 70,5% | 221,15 | +491,9% |
| 50% | 128 | 63,7% | 390,16 | +944,2% |
| 30% | 256 | 59,9% | 745,68 | +1.895% |
| 20% | 256 | 51,2% | 5.297,1 | +14.077% |

Conclusión: el híbrido mejora la curva frente a ASVD puro (r=192/S50% 221 vs
ASVD 5.266 a r512), pero el ROI sigue malísimo en este 0.5B: ahorrar ~4,5% de
bytes cuesta +3,6% PPL; 8,4% cuesta +18,8%; 11,3% +35%. No justifica tocar el
artefacto/kernel sin optimización por capa + recuperación (fine-tuning).

## Sensibilidad por capa y compresión selectiva (continuación)
PPL baseline 37,3643; config S=50% canales exactos + r=192 por capa, aplicada
a UNA capa a la vez (24 corridas):
- L00: +23,5%; L23: +47,6% (muy sensibles, bordes).
- L01..L21 (excepto L03 +8,8%, L04 +5,3%): mayoría +0,4% a +3%; L20 +0,1%,
  L12 +0,4%, L16 +0,5%, L14 +0,7%, L01 +1,0%.
- L09 dio −1,2% (ruido/beneficio).

Combinando las capas menos sensibles (S50/r192 en cada una; bytes de modelo
estimados con MLP≈63,6% de params, ratio por capa 70,5%):
| capas comprimidas | PPL | Δ PPL | Bytes modelo |
|---:|---:|---:|---:|
| 4 (L20,12,16,14) | 37,738 | **+1,0%** | **96,9% (−3,1%)** |
| 8 | 43,767 | +17,1% | 93,7% (−6,3%) |
| 12 | 49,340 | +32,1% | 90,6% (−9,4%) |

Conclusión: la asignación por sensibilidad mejora muchísimo el uniforme
(+1% PPL por 4 capas vs +492% con todas), pero el ROI total es chico:
~3% de bytes por +1% PPL; el resto se vuelve caro rápido. No compensa la
complejidad de kernel/artefacto frente a embed.i8 (12–23% de bytes a ~0% PPL).
