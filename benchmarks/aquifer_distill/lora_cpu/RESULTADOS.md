# Factibilidad de LoRA en CPU sobre 0.5B (18 Dic 2026)

Prueba mínima de pipeline, no de calidad:
- Base: `qwen05_affine` dequantizado a float32 en memoria (~2 GB), congelado.
- LoRA rango 2 sobre gate/up/down de las 24 capas (830k params, 3,3 MB).
- Datos: 40 pares (pregunta capital → respuesta del 7B) de los 50 guardados en
  `facts_qwen7b_affine.json`; holdout 10 pares; plantilla chat; loss solo en
  tokens de respuesta (incluye `<|im_end|>`).
- CPU 4 hilos, AdamW lr=5e-4, 3 épocas:
  - Loss train medio: 0,63 → 0,26 → 0,10.
  - Loss holdout CE: 1,666 → **0,543**.
  - Tiempo total: **120 s** (~0,75 s/paso); adapter 3,3 MB.

Conclusión: el pipeline LoRA en CPU es técnicamente viable para juguetes
pequeños (pocas decenas de ejemplos cortos); no mide calidad generativa real,
no reemplaza a la GPU para destilación de verdad, y el motor Aquifer todavía no
carga LoRA (habría que fusionar el adaptador o implementar carga en el artefacto).

## Fusión del LoRA en artefacto y evaluación (misma sesión)
- `fuse_lora_artifact.py`: W_new = W + (B·A)/rank para gate/up/down de las 24
  capas, re-cuantizado affine group32 (err ~0.003), resto de tensores copiado
  byte a byte; artefacto en `/tmp/opencode/aquifer_lora/art_qwen05_lora`
  (426 MB, no reemplaza al canónico).
- `eval_lora_facts.py` (50 capitales, greedy 8 tokens):
  - base: 16/50 estrictos, 22/50 alias (12,4 s).
  - LoRA: 17/50 estrictos, 23/50 alias (14,6 s). Único cambio: Noruega pasó
    de "Stockholm." a "Oslo" correcto; el resto igual.
- Prueba general "Explica brevemente qué es un puntero en C++":
  - base: "Un puntero en C++ es una estructura de datos que permite almacenar..."
  - LoRA: **"Um, um, um, um, um, ..."** — colapso por sobreajuste a 40
    respuestas cortas sin mezcla/regularización.
- Conclusión: el pipeline completo (entrenar→fusionar→medir) funciona en CPU,
  pero el LoRA minimal **no mejora conocimiento y degrada el lenguaje general**;
  confirma que destilación seria requiere dataset amplio/mezclado, validación
  general y GPU.

## Segunda prueba: LoRA mezclado con replay de texto general
- `train_lora_mix.py`: igual que antes (r=2, 40 QA train / 10 holdout) pero
  lr=2e-4 y se intercalan 32 ventanas de 48 tokens de `corpus_es` con loss de
  next-token (replay general), 2 épocas (110 s CPU).
- Loss: QA holdout 1,666 → **0,467**; texto general holdout 5,358 → **4,679**.
- Fusión `art_qwen05_lora_mix` y evaluación:
  - capitales 50: 16/50 → **17/50** estricta (22 → 23 alias), único cambio
    Noruega (Oslo correcto).
  - prompt general C++: **recuperó la coherencia** (igual que base), ya no
    colapsa a "Um, um...".
- Conclusión: el replay/mezcla evita el colapso del toy y valida el pipeline
  entrenar→fusionar→evaluar en CPU; el +1/50 en capitales sigue siendo
  insignificante y no es destilación real (falta dataset amplio + GPU).
