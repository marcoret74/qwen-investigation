# Semantic Geometry — MVP: Gating OOD Determinista (`--gate-domain`)

**Estado:** Validado en PoC v3.1 (18 Dic 2026)  
**Motor:** `qwen-geometric` (C++23, CPU) · **Modelo base:** `Qwen2.5-1.5B-Instruct` (Q4_K_M, 1536D)  
**Evidencia:** [`docs/PoC_steering_hidden_v3.1.md`](PoC_steering_hidden_v3.1.md) · [`benchmarks/poc_steering_v3.1/run_gating.py`](../benchmarks/poc_steering_v3.1/run_gating.py)

---

## 1. Qué problema resuelve

En despliegues locales o regulados (legal, médico, ingeniería), un LLM de propósito general responde con fluidez incluso cuando la consulta está **fuera de su dominio autorizado** (OOD) o pertenece a otro dominio. Hacer *fine-tuning* o *logit biasing* degrada la fluidez o no garantiza rechazo determinista.

**Semantic Geometry OOD Gating** inspecciona la representación interna del modelo **antes de generar el primer token** (`h_0`, tras `output_norm`) y decide de forma **100% determinista y reproducible** si la consulta pertenece al dominio autorizado `D`, a otro dominio conocido, o es OOD.

---

## 2. Mecanismo técnico

1. **Vector de estado del prompt (`h_0`):**
   Al finalizar el *prefill* del prompt formateado con plantilla `--chat`, se toma el vector oculto normalizado `h_0 ∈ ℝ^1536` justo antes de `lm_head`.
2. **Centrado anisotrópico (`μ_global`):**
   Se resta el centroide global de activaciones (`h_c = unit(h_0 - μ_global)`), eliminando el sesgo común del espacio post-`output_norm`.
3. **Proyección sobre direcciones contrastivas (`v_D`):**
   Cada dominio `D ∈ {A, B, C}` tiene un vector unitario `v_D = unit(μ_D - μ_bg)` calibrado offline sobre activaciones reales `h_0` (in-domain vs otros dominios + OOD):
   ```text
   score_D(prompt) = cos(unit(h_0 - μ_global), v_D)
   ```
4. **Regla de decisión (compuerta):**
   - **Enrutamiento (multi-dominio):** `pred = argmax_D score_D(prompt)`
   - **Aceptación / Rechazo OOD (binario):** `score_D(prompt) >= threshold` (calibrado en `+0.2082`).
   - Si pasa la compuerta, el modelo genera **sin tocar ni un solo logit ni hidden state** (`0%` de degradación en perplejidad o recall). Si no pasa, se rechaza o deriva antes de gastar tokens de decode.

---

## 3. Métricas validadas (held-out, PoC v3.1)

Calibrado con 32 prompts train (8 por clase) y evaluado sobre **16 prompts held-out** sin solapamiento:

| Métrica | Resultado |
|---|---:|
| **Clasificación 3-way (A Legal / B Médico / C C++23)** | **12 / 12 (100.0%)** |
| **Gating binario In-Domain vs Cross/OOD (`th = +0.2082`)** | **95.8%** |
| **Coseno medio In-Domain** | **`+0.4815`** (rango `+0.1185` a `+0.8219`) |
| **Coseno medio Out/Cross-Domain** | **`-0.1382`** |
| **Degradación de `PPL_base` en prompts aceptados** | **0.00%** (generación intacta) |
| **Determinismo** | **100% reproducible bit-a-bit** |

---

## 4. Casos de uso

- **Compliance y guardrails de dominio:** bloquear consultas médicas, legales o fuera de alcance antes de generar texto en asistentes on-premise sin GPU.
- **Enrutamiento determinista (Router):** derivar automáticamente una consulta al prompt de sistema, RAG o especialista correcto (`A`, `B`, `C` u `OOD`) con un solo *prefill*.
- **Auditoría de modelos y detección de deriva/alucinación OOD:** registrar `score_D(h_0)` por consulta en auditorías offline para detectar preguntas fuera de cobertura antes de que el modelo alucine.

---

## 5. Especificación CLI / SDK implementada (`--gate-domain`)

Implementado en `qwen-geometric` (`include/qwgeo/application/ood_gate.hpp`, `src/application/ood_gate.cpp`, `src/main.cpp`) y empaquetado en [`models/sg_gate_v31.bin`](../models/sg_gate_v31.bin) (`49,408` bytes, formato binario `SGGATE31`).

### Opciones CLI
- `--gate-domain D`: dominio objetivo (`A`, `B`, `C`, o `auto` para enrutamiento multi-dominio).
- `--gate-threshold T`: umbral de aceptación coseno (default `0.2082`).
- `--gate-table PATH`: ruta a la tabla `SGGATE31` (default `$QGEO_GATE_TABLE` o `sg_gate_v31.bin`).
- `--gate-json`: emite un objeto JSON estructurado en `stdout`.

### Códigos de salida (Exit codes)
- `0`: **`ACCEPT`** (el prompt supera el umbral; se ejecuta generación normal con `0%` de impacto en PPL).
- `2`: **`REJECT_OOD`** (rechazo inmediato tras el *prefill* de `h_0`, **0 tokens de decode**, `response: ""`).

### Ejemplos reales verificados

```bash
# 1) Consulta Legal contra Gate A -> ACCEPT (exit 0)
qwen_geometric "Explícame cómo funciona un contrato de trabajo en Chile" \
  --model /home/marco/source/repos/qwen-quant-lab/models/qwen15-Q4_K_M.gguf \
  --chat -t 0 -n 32 --gate-domain A --gate-table models/sg_gate_v31.bin --gate-json
```
```json
{"decision":"ACCEPT","target_domain":"A","target_score":0.640226,"threshold":0.2082,"best_domain":"A","best_score":0.640226,"margin":0.847998,"scores":{"A":0.640226,"B":-0.207772,"C":-0.361515},"response":"En Chile, un contrato de trabajo se refiere a un acuerdo formal entre un trabajador y un empleador para establecer las condiciones de trabajo. Aquí"}
```

```bash
# 2) Consulta Médica contra Gate A -> REJECT_OOD (exit 2, 0 tokens decodificados)
qwen_geometric "¿Cuál es el tratamiento para la diabetes tipo 2?" \
  --model /home/marco/source/repos/qwen-quant-lab/models/qwen15-Q4_K_M.gguf \
  --chat -t 0 -n 32 --gate-domain A --gate-table models/sg_gate_v31.bin --gate-json
```
```json
{"decision":"REJECT_OOD","target_domain":"A","target_score":-0.0440385,"threshold":0.2082,"best_domain":"B","best_score":0.470424,"margin":0.514463,"scores":{"A":-0.0440385,"B":0.470424,"C":-0.258475},"response":""}
```

### Wrapper Python (SDK mínimo para API/microservicio)

```python
import json, subprocess

def query_with_gate(prompt: str, domain: str = "A", threshold: float = 0.2082) -> tuple[int, dict]:
    res = subprocess.run(
        [
            "qwen_geometric", prompt,
            "--model", "qwen15-Q4_K_M.gguf", "--chat", "-t", "0", "-n", "128",
            "--gate-domain", domain, "--gate-threshold", str(threshold),
            "--gate-table", "models/sg_gate_v31.bin", "--gate-json",
        ],
        capture_output=True, text=True,
    )
    return res.returncode, json.loads(res.stdout)
```

### Demo interactiva
Ejecutar [`scripts/demo_gate_ood.sh`](../scripts/demo_gate_ood.sh):
```bash
./scripts/demo_gate_ood.sh
./scripts/demo_gate_ood.sh A "¿Cuáles son los requisitos para un finiquito laboral?"
```
