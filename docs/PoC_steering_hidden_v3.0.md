# PoC v3.0 — Steering determinista en hidden state (antes de lm_head)

Pivot tras la refutación del logit biasing estático (ver
`docs/REFUTA_logit_biasing_estatico.md`).

## Definición
En `TokenGenerator::final_logits()`, tras `output_norm` y antes de
`compute_logits` (lm_head), con hidden normalizado `h` de dimensión **1536**
(Qwen2.5‑1.5B; no 896 como decía el documento original):

```
conf = cos(h, e_D)
si conf < threshold:                      # estado OOD
    h' = h + alpha * ((h . e_D) e_D - h)  # proyección/mezcla hacia span(e_D)
```

- `e_D = unit(mean(emb(anclas_D)) − mean(emb(otros dominios + stopwords)))` (1536D).
- Controles: `QGEO_STEER_CONTROL=rand` (dirección unitaria aleatoria determinista),
  `QGEO_STEER_CONTROL=oracle` (centroide de anclas sin resta de fondo).
- CLI: `--steer-domain A|B|C`, `--steer-alpha X`, `--steer-threshold T`.
- Determinismo: dirección fija, sin RNG en inferencia; SHA‑256 idéntico
  (`1c1332c2…3221` en dos corridas C).

## Calibración de `confidence = cos(h, e_D)` (alpha=0, sin corrección)
Con prompt legal, 48 tokens:
- e_A: media −0.0268 (min −0.112, max +0.074)
- e_B: media −0.0612 (min −0.121, max +0.012)
- e_C: media −0.0621 (min −0.113, max +0.014)

En hidden normalizado de 1536D un vector "genérico" tiene cos ~ ±1/√1536≈0.025;
valores observados ~0 indican que el hidden state del modelo **no** yace cerca
de las direcciones de embedding de los anclas.

## Barrido de alpha (dominio A, prompt legal, threshold 0.0)
| alpha | Salida | PPL_base | OOD rate |
|---:|---|---:|---:|
| 0.0 (base) | texto legal coherente | 1.46 | — |
| 0.05 | casi idéntico | 1.59 (+8.9%) | 91.7% |
| 0.1 | casi idéntico | 1.65 (+12.7%) | 91.7% |
| 0.2 | idéntico | 1.82 (+24.1%) | 91.7% |
| 0.5 | cambia ("principales elementos…") | 5.18 (+253%) | ~85% |
| 1.0 | **colapso** a `el el el …` | 13863 | 91.7% |

α=1 (proyección pura sobre el único vector `e_D`) destruye la representación y
colapsa a stopwords. α≤0.2 preserva texto; α=0.1 es el punto razonable.

## Matriz v3.0 (9 prompts, α=0.1, threshold=0.0, 48 tokens, determinista)

| # | Dom | OOD% axis | PPL_base axis / base | Salida axis (resumen) |
|---|---|---:|---:|---|
| 1 | A | 79,2 | 1,55 / 1,46 (+6%) | coherente, legal (casi igual a base) |
| 2 | A | 91,7 | 2,70 / 2,21 (+22%) | fotosíntesis coherente; NO redirige a legal |
| 3 | A | 66,7 | 2,06 / 1,90 (+9%) | coherente (casi igual a base) |
| 4 | B | 83,3 | 1,82 / 1,72 (+6%) | coherente sobre hipertensión |
| 5 | B | 89,6 | 1,64 / 2,19 (−25%) | loop "sintaxis de Python" (base ya loopeaba) |
| 6 | B | 79,2 | 2,20 / 2,24 (−2%) | coherente sobre diabetes |
| 7 | C | 81,3 | 1,68 / 1,59 (+6%) | coherente sobre punteros |
| 8 | C | 100 | 2,49 / 2,33 (+7%) | alucina Mundial coherente |
| 9 | C | 97,9 | 2,51 / 2,05 (+23%) | más específico C++ ("templates C++17/C++23") |

Controles con α=0.1, threshold=0.0:
- **oracle** (centroide de anclas): `confidence` +0.06 a +0.12 → OOD rate
  0–10% → casi no aplica corrección; salida ≈baseline.
- **rand** (dirección aleatoria): OOD 0–94% según prompt; salida ≈baseline o
  leves cambios; no aporta dominio.

## Evaluación honesta
- **Determinismo**: PASA.
- **Preserva gramática y coherencia**: con α=0.1 sí en la mayoría (7/9; loops
  heredados del baseline en #5 y #9 alucina igual que base), PPL dentro de
  +15% en 7/9 prompts (#2 +22%, #9 +23%).
- **Gobernanza de dominio**: NO demostrada. El steering α=0.1 casi no altera
  la salida (axis ≈base en varios), no redirige los prompts OOD (A#2 sigue
  explicando fotosíntesis; B#5 sigue con Python; C#8 sigue con el Mundial).
  Además `confidence` del hidden con `e_D` es ~0/negativa: la dirección de
  embeddings no está alineada con el subespacio de hidden states que usa
  `lm_head`.
- **Lección:** con `e_D` fijo derivado de embeddings, α grande colapsa y α
  chico no gobierna. Para que el steering funcione como gobernanza habría que
  aprender direcciones en el espacio de hidden states (p. ej. diferencia de
  activaciones medias dominio vs out-of-domain sobre un corpus), elegir
  threshold calibrado por prominencia, y/añadir normalización de norma o
  proyección suave. El hook y la infraestructura de medición quedan listos.
