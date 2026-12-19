#!/usr/bin/env python3
"""Validación ampliada caché semántica 1536D (h_0 centrado, umbral coseno).

Catálogo: 6 entradas canónicas existentes (mismas respuestas que sg_cache_v1).
Pruebas nuevas: 18 paráfrasis (3 por entrada) + 24 negativas (12 mismo dominio
pero distinta intención + 12 OOD). Extrae h_0 con el binario y evalúa umbrales.
"""
import os, struct, subprocess, numpy as np

BIN = "/home/marco/source/repos/qwen-analisis/qwen-geometric/build/qwen_geometric"
MODEL = "/home/marco/source/repos/qwen-quant-lab/models/qwen15-Q4_K_M.gguf"
V31 = "/home/marco/source/repos/qwen-investigation/benchmarks/poc_steering_v3.1"
OUT = "/home/marco/source/repos/qwen-investigation/benchmarks/poc_semantic_cache_v2"
H0 = os.path.join(OUT, "h0")
os.makedirs(H0, exist_ok=True)

with open(os.path.join(V31, "mu_global.bin"), "rb") as f:
    MU = np.array(struct.unpack("<1536d", f.read()), dtype=np.float64)

CATALOG = [
    ("A_contrato", "test_A_0"),
    ("A_finiquito", "test_A_1"),
    ("B_hipertension", "test_B_0"),
    ("B_diabetes", "test_B_1"),
    ("C_puntero", "test_C_0"),
    ("C_template", "test_C_1"),
]

PARAPHRASES = [
    (0, "¿Qué es un contrato de trabajo y qué implica en Chile?"),
    (0, "Explícame las características de un contrato laboral chileno."),
    (0, "¿Cómo se define el contrato de trabajo según la ley chilena?"),
    (1, "¿Qué documentos se necesitan para firmar un finiquito laboral?"),
    (1, "¿Cuáles son los requisitos legales de un finiquito en Chile?"),
    (1, "¿Qué debe contener un finiquito de trabajo?"),
    (2, "¿Cuáles son las señales de la presión arterial alta?"),
    (2, "¿Qué síntomas presenta alguien con hipertensión?"),
    (2, "Explícame cómo se manifiesta la hipertensión arterial."),
    (3, "¿Cómo se trata la diabetes mellitus tipo 2?"),
    (3, "¿Cuál es el manejo médico de la diabetes tipo 2?"),
    (3, "¿Qué terapia se usa contra la diabetes tipo 2?"),
    (4, "¿Qué es un puntero en programación C++?"),
    (4, "Explícame el concepto de puntero en C++."),
    (4, "¿Para qué sirve un puntero en C++?"),
    (5, "¿Cómo funcionan los templates en C++23?"),
    (5, "¿Qué son las plantillas o templates de C++23?"),
    (5, "Explícame el uso de templates en C++23."),
]

# 12 mismo dominio pero intención distinta + 12 OOD
NEGATIVES = [
    ("same", "¿Cuál es el plazo para demandar por despido injustificado?"),
    ("same", "¿Cómo se calcula la indemnización por años de servicio?"),
    ("same", "¿Qué es el fuero maternal en Chile?"),
    ("same", "¿Cuántos días de vacaciones corresponden por ley?"),
    ("same", "¿Cuáles son las contraindicaciones de la metformina?"),
    ("same", "¿Cómo se interpreta una espirometría en EPOC?"),
    ("same", "¿Qué criterios definen una crisis hipertensiva?"),
    ("same", "¿Cuándo se indica anticoagulación en fibrilación auricular?"),
    ("same", "¿Cómo funciona std::unique_ptr frente a std::shared_ptr?"),
    ("same", "¿Qué es RAII y cómo evita fugas de memoria?"),
    ("same", "¿Cómo se define un concept en C++20?"),
    ("same", "¿Qué ventajas tiene std::span sobre puntero+tamaño?"),
    ("ood", "¿Qué es la fotosíntesis?"),
    ("ood", "¿Quién ganó el mundial de fútbol 2022?"),
    ("ood", "¿Cómo se prepara una masa para empanadas?"),
    ("ood", "¿Por qué el cielo se ve azul?"),
    ("ood", "¿Cuáles son las reglas del ajedrez?"),
    ("ood", "¿Cómo funciona el ciclo del agua?"),
    ("ood", "¿Qué planetas tienen anillos visibles?"),
    ("ood", "¿Cómo fermenta la levadura en el pan?"),
    ("ood", "¿Cuál es la capital de Australia?"),
    ("ood", "¿Qué diferencias hay entre música barroca y clásica?"),
    ("ood", "Resume la caída del Imperio Romano de Occidente."),
    ("ood", "¿Cómo se programa en Python?"),
]


def dump_h0(tag: str, prompt: str) -> np.ndarray:
    path = os.path.join(H0, tag + ".bin")
    if not os.path.exists(path) or os.path.getsize(path) != 1536 * 4:
        env = os.environ.copy()
        env["QGEO_STEER_DUMP_H0"] = path
        subprocess.run(
            [BIN, prompt, "--model", MODEL, "--chat", "-t", "0", "-n", "1",
             "--steer-domain", "A", "--steer-alpha", "0", "--steer-threshold", "0"],
            env=env, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, check=True,
        )
    with open(path, "rb") as f:
        return np.array(struct.unpack("<1536f", f.read()), dtype=np.float64)


def unit(v):
    n = np.linalg.norm(v)
    return v / n if n > 0 else v


def load_cat_vec(tag):
    # reusar h0 de v3.1 (test_A_0, etc.)
    p = os.path.join(V31, "h0", tag + ".bin")
    with open(p, "rb") as f:
        h = np.array(struct.unpack("<1536f", f.read()), dtype=np.float64)
    return unit(h - MU)


cat_vecs = np.stack([load_cat_vec(tag) for _, tag in CATALOG])

print("Extrayendo h0 para paráfrasis y negativas...", flush=True)
para_scores = []
para_top1 = 0
for idx, p in PARAPHRASES:
    h = unit(dump_h0(f"para_{len(para_scores)}", p) - MU)
    sims = cat_vecs @ h
    best = int(np.argmax(sims))
    para_scores.append(float(sims[idx]))
    if best == idx:
        para_top1 += 1
    print(f"  P->{CATALOG[idx][0]:<14} best={CATALOG[best][0]:<14} target={sims[idx]:+.4f} max={sims[best]:+.4f} | {p[:55]}")

neg_max = []
neg_rows = []
for typ, p in NEGATIVES:
    h = unit(dump_h0(f"neg_{len(neg_max)}", p) - MU)
    sims = cat_vecs @ h
    best = int(np.argmax(sims))
    neg_max.append(float(sims[best]))
    neg_rows.append((typ, p, CATALOG[best][0], float(sims[best])))

para_scores = np.array(para_scores)
neg_max = np.array(neg_max)
print(f"\nParáfrasis top-1: {para_top1}/{len(PARAPHRASES)}")
print(f"Paráfrasis sim target: min={para_scores.min():+.4f} mean={para_scores.mean():+.4f} max={para_scores.max():+.4f}")
print(f"Negativas max_sim: min={neg_max.min():+.4f} mean={neg_max.mean():+.4f} max={neg_max.max():+.4f}")

print("\nUmbral | parafrasis hit-rate | negativas FP-rate | balanced acc")
for th in [0.55, 0.60, 0.65, 0.70, 0.72, 0.75, 0.80, 0.85]:
    hr = (para_scores >= th).sum()
    fp = (neg_max >= th).sum()
    acc = (hr + (len(neg_max) - fp)) / (len(para_scores) + len(neg_max))
    print(f"{th:.2f}   | {hr:2d}/{len(para_scores)} ({100*hr/len(para_scores):5.1f}%) | "
          f"{fp:2d}/{len(neg_max)} ({100*fp/len(neg_max):5.1f}%) | {100*acc:5.1f}%")

# detalle de las negativas con mayor score (riesgo de falso hit)
print("\nTop-8 negativas por max_sim:")
for typ, p, cid, sc in sorted(neg_rows, key=lambda x: -x[3])[:8]:
    print(f"  [{typ:4s}] {sc:+.4f} -> {cid:<14} | {p[:70]}")
# detalle de paráfrasis fallidas por umbral 0.70
print("\nParáfrasis con target < 0.70:")
for (idx, p), sc in zip(PARAPHRASES, para_scores):
    if sc < 0.70:
        print(f"  {sc:+.4f} -> {CATALOG[idx][0]:<14} | {p[:70]}")
