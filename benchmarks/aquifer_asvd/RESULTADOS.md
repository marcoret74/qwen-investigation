# ASVD activación-consciente (diagonal RMS) en MLP 0.5B — NEGATIVO (18 Dic 2026)

Oráculo PyTorch `qwen05_affine`, calibración de activaciones en primeros 256
tokens (RMS por canal de entrada `h_mlp` para gate/up y de `silu(gate)*up` para
down), escalado `W_eff = W·diag(s)`, SVD vía Gram del `W_eff`, factores float32.
PPL ES 512 tokens (segunda mitad), baseline 37,3643.

| r | Bytes MLP vs full | ASVD PPL | Δ vs baseline | (SVD plano, referencia) |
|---:|---:|---:|---:|---:|
| 768 | 101,5% | 86,687 | **+132,0%** | 23.908 (+63.885%) |
| 640 | 84,6% | 357,916 | +857,9% | 34.559 |
| 512 | 67,7% | 5.266,27 | +13.994% | 317.804 |
| 384 | 50,8% | 58.586,0 | +156.697% | 6,8M |

La ponderación por activaciones **mejora mucho** frente a SVD plano (r=768:
23.908 → 86,7), pero **sigue siendo inviable**: al único r con ahorro real
(<757) la PPL explota. No se tocó el motor.
