# Línea base de calidad (capitales, 50 hechos) antes de destilar — 18 Dic 2026

Protocolo: misma pregunta/respuesta que `qwen-quant-lab` (50 capitales, 8
tokens, plantilla chat, greedy). Motores: artefactos Aquifer `*_affine` (4-bit
afín + embed.i8) con `--prefill-batch 16 --mem-policy auto`; 1.5B referencia
previa de qwen-geometric Q4_K_M (misma evaluacion estricta/alias).

| Modelo | Estricta | Alias | p50 por hecho | Total 50 |
|---|---:|---:|---:|---:|
| qwen05_affine (0.5B) | 16/50 | 22/50 | 265 ms | 13,4 s |
| qwen15 Q4_K_M* (1.5B) | 35/50 | 38/50 | — | — |
| qwen3b_affine (3B) | 38/50 | 41/50 | 1.636 ms | 84,8 s |
| **qwen7b_affine (7B)** | **41/50** | **44/50** | **3.582 ms** | **188,7 s** |

*dato previo de la investigación (qwen-geometric), no corrido con Aquifer.

Lectura: 7B gana +6 estrictos/+6 alias sobre 1.5B y +3/+3 sobre 3B, pero a
~2,2× la latencia del 3B (y el 0.5B queda muy lejos: 16/50). La brecha
7B↔3B/1.5B es medible pero ya chica; destilar 7B→1.5B/3B es una línea con
sentido de calidad, pero requiere entrenamiento (GPU).
