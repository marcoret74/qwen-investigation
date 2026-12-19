# PoC — Caché Semántica 1536D (`--cache-table`) + Gating OOD

**Estado:** Implementado y verificado end-to-end (18 Dic 2026)  
**Motor:** `qwen-geometric` (`src/application/semantic_cache.cpp`, `include/qwgeo/application/semantic_cache.hpp`)  
**Artefacto:** [`models/sg_cache_v2.bin`](../models/sg_cache_v2.bin) (`87,521` bytes, formato `SGCACH16`)  
**Benchmark:** [`benchmarks/poc_semantic_cache_v1/test_paraphrases.py`](../benchmarks/poc_semantic_cache_v1/test_paraphrases.py)

---

## 1. Arquitectura de 3 salidas en una sola pasada de *prefill*

En vez de proyectar a 3D (que pierde 1533 dimensiones y colisiona consultas distintas), el catálogo de respuestas ya resueltas y validadas se almacena directo en **1536D** usando `unit(h_0 - μ_global)`:

1. **`CACHE_HIT`** (`cos >= cache_threshold`, ej. `0.70`): devuelve la respuesta pre-validada al instante (**0 `lm_head`, 0 tokens de decode, 0% riesgo de alucinación**).
2. **`ACCEPT` + Generación** (`cos < cache_threshold`, `gate_score >= 0.2082`): consulta nueva dentro del dominio autorizado; genera normalmente con `qwen_geometric`.
3. **`REJECT_OOD`** (`cos < cache_threshold`, `gate_score < 0.2082`): rechaza antes del decode (`exit 2`).

---

## 2. Separación medida: paráfrasis vs preguntas distintas (held-out)

Catálogo de 6 preguntas canónicas (2 Legal, 2 Médico, 2 C++23) evaluado contra 6 paráfrasis y 10 preguntas distintas/OOD:

- **Top-1 match de paráfrasis:** **5 / 6**
- **Rango de similitud en paráfrasis:** `+0.3505` a **`+0.8467`** (media `+0.6388`)
- **Rango `max_sim` en 10 preguntas distintas/OOD:** `+0.1347` a **`+0.5958`** (media `+0.3178`)
- **Cero falsos positivos (`0 / 10`):** con `threshold = 0.70` (por encima del máximo distinto `+0.5958`), las paráfrasis cercanas (`+0.8467` contrato, `+0.7815` finiquito, `+0.8283` puntero) hacen hit directo sin riesgo de colisión, y las más distantes pasan limpiamente al flujo `OodGate`.

---

## 3. Verificación end-to-end en `qwen_geometric`

```bash
qwen_geometric "<prompt>" --model qwen15-Q4_K_M.gguf --chat -t 0 -n 48 \
  --cache-table models/sg_cache_v2.bin --cache-threshold 0.70 \
  --gate-domain A --gate-table models/sg_gate_v31.bin --gate-json
```

- **Paráfrasis Legal** (*"¿De qué manera opera un contrato laboral en Chile?"*): `decision="CACHE_HIT"`, `cache_id="A_contrato"`, `cache_score=0.846669`, `exit=0`.
- **Legal nueva** (*"¿Cómo se regula la jornada extraordinaria de trabajo?"*): `cache hit=0 (0.2435)`, `decision="ACCEPT"`, `target_score=0.605688`, genera respuesta normal, `exit=0`.
- **OOD** (*"¿Qué es la fotosíntesis?"*): `cache hit=0 (0.2726)`, `decision="REJECT_OOD"`, `target_score=0.0295424`, `exit=2`.
