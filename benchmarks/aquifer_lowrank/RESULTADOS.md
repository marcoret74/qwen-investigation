# Low-rank MLP por SVD (sin calibrar) — 18 Dic 2026

Oráculo PyTorch `qwen05_affine` (0.5B), embed/atención int4 del artefacto,
factorización SVD exacta de gate/up/down por capa (Gram eig 896×896), factors
float32, PPL ES 512 tokens segunda mitad.

- Sanity r=896 (rango completo): PPL 37,3643 = baseline exacto (0,0%).
- El espectro de las matrices MLP es **muy plano**: truncar incluso 1,8% de
  dimensiones (r=880) ya multiplica PPL por ~5,4.

| r | % bytes MLP (vs full) | PPL ES | Δ vs baseline |
|---:|---:|---:|---:|
| 896 | 118,4% | 37,364 | 0,0% (control exacto) |
| 880 | 116,3% | 202,562 | **+442,1%** |
| 800 | 105,7% | 14.669,2 | +39.160% |
| 768 | 101,5% | 23.907,5 | +63.885% |
| 640 | 84,6% | 34.559,3 | +92.393% |
| 512 | 67,7% | 317.803,9 | +850.455% |
| 384 | 50,8% | 6.812.570,7 | +18,2M% |
| 256 | 33,8% | 176.639,9 | +472.651% |

Nota: `r*(1/4864+1/896) > 1` para r>756; low-rank sólo ahorra bytes por debajo
de r≈756. Y ahí la PPL ya explotó.

Conclusión: **SVD plano no sirve** en Qwen2.5-0.5B (matrices casi rango completo
y sensibilidad acumulada en 72 matrices MLP). Para low-rank real habría que ir a
métodos con calibración de activaciones + canales sparse exactos (ASVD, R-Sparse,
SVD-LLM con reconstrucción) y/o fine-tuning; no es un free-lunch training-free.
