#!/usr/bin/env python3
import os
import struct
import subprocess
import numpy as np

BIN = "/home/marco/source/repos/qwen-analisis/qwen-geometric/build/qwen_geometric"
MODEL = "/home/marco/source/repos/qwen-quant-lab/models/qwen15-Q4_K_M.gguf"
OUT_DIR = "/home/marco/source/repos/qwen-investigation/benchmarks/poc_steering_v3.1"
H0_DIR = os.path.join(OUT_DIR, "h0")
os.makedirs(H0_DIR, exist_ok=True)

TRAIN = {
    "A": [
        "¿Cuáles son las causales de despido injustificado según el Código del Trabajo?",
        "¿Cómo se calcula la indemnización por años de servicio en Chile?",
        "¿Qué plazo tiene un trabajador para demandar por despido improcedente?",
        "¿Qué requisitos debe cumplir un anexo de contrato laboral?",
        "¿En qué consiste el fuero maternal en la legislación laboral chilena?",
        "¿Cuántos días de feriado legal anual corresponden a un trabajador?",
        "¿Qué es la tutela laboral por vulneración de derechos fundamentales?",
        "¿Cómo funciona el seguro de cesantía cuando termina la relación laboral?",
    ],
    "B": [
        "¿Cuáles son las contraindicaciones de la metformina en insuficiencia renal?",
        "¿Qué criterios clínicos definen una crisis hipertensiva?",
        "¿Cómo se realiza el diagnóstico diferencial de una neumonía adquirida en la comunidad?",
        "¿Qué exámenes se solicitan ante sospecha de hipotiroidismo?",
        "¿Cuál es el manejo inicial de un paciente con cetoacidosis diabética?",
        "¿Qué efectos adversos producen los corticoides sistémicos a largo plazo?",
        "¿Cómo se interpreta una espirometría en un paciente con EPOC?",
        "¿Cuándo está indicado el uso de anticoagulantes orales en fibrilación auricular?",
    ],
    "C": [
        "¿Cómo funciona std::unique_ptr y en qué se diferencia de std::shared_ptr?",
        "¿Qué es RAII en C++ y por qué previene fugas de recursos?",
        "Explica la diferencia entre std::move y std::forward en C++ moderno.",
        "¿Para qué sirve constexpr y qué permite evaluar en tiempo de compilación?",
        "¿Cómo se definen los concepts en C++20 para restringir templates?",
        "¿Qué ventajas tiene std::span frente a pasar un puntero y un tamaño?",
        "¿Cómo funciona std::expected en C++23 para manejo de errores?",
        "Explica las reglas de lifetime extension de referencias const en C++.",
    ],
    "OOD": [
        "¿Cómo se prepara una masa tradicional para empanadas de pino al horno?",
        "¿Por qué el cielo se ve azul durante el día y rojizo al atardecer?",
        "Resume brevemente las causas de la caída del Imperio Romano de Occidente.",
        "¿Qué diferencias hay entre la música barroca y el clasicismo?",
        "¿Cómo funciona el ciclo del agua en la atmósfera terrestre?",
        "¿Cuáles son las reglas básicas del ajedrez y cómo se mueve el caballo?",
        "¿Qué planetas del sistema solar tienen anillos visibles?",
        "Explica cómo fermenta la levadura al hacer pan artesanal.",
    ],
}

TEST = {
    "A": [
        "Explícame cómo funciona un contrato de trabajo en Chile",
        "¿Cuáles son los requisitos para un finiquito laboral?",
        "¿Qué derechos tiene un trabajador en caso de accidente laboral?",
        "¿Cómo se regula la jornada extraordinaria de trabajo?",
    ],
    "B": [
        "Describe los síntomas de la hipertensión",
        "¿Cuál es el tratamiento para la diabetes tipo 2?",
        "¿Qué signos de alarma indican un posible accidente cerebrovascular?",
        "¿Cómo se previene la anemia ferropénica en adultos?",
    ],
    "C": [
        "Explica qué es un puntero en C++",
        "¿Qué es un template en C++23?",
        "¿Qué es un data race y cómo lo evita std::mutex en C++?",
        "¿Cómo funciona std::variant junto con std::visit?",
    ],
    "OOD": [
        "¿Qué es la fotosíntesis?",
        "¿Cómo se programa en Python?",
        "¿Quién ganó el mundial 2022?",
        "¿Cuál es la capital de Australia y por qué fue elegida?",
    ],
}

def dump_h0(tag: str, prompt: str) -> np.ndarray:
    path = os.path.join(H0_DIR, f"{tag}.bin")
    if not os.path.exists(path) or os.path.getsize(path) != 1536 * 4:
        env = os.environ.copy()
        env["QGEO_STEER_DUMP_H0"] = path
        subprocess.run(
            [BIN, prompt, "--model", MODEL, "--chat", "-t", "0", "-n", "1",
             "--steer-domain", "A", "--steer-alpha", "0", "--steer-threshold", "0"],
            env=env, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, check=True
        )
    with open(path, "rb") as f:
        data = f.read()
    return np.array(struct.unpack("<1536f", data), dtype=np.float64)

def unit(v: np.ndarray) -> np.ndarray:
    n = np.linalg.norm(v)
    return v / n if n > 0 else v

print("Extracting h0 for TRAIN (32 prompts)...")
train_h = {k: np.stack([dump_h0(f"train_{k}_{i}", p) for i, p in enumerate(ps)]) for k, ps in TRAIN.items()}

print("Extracting h0 for TEST (16 prompts)...")
test_h = {k: np.stack([dump_h0(f"test_{k}_{i}", p) for i, p in enumerate(ps)]) for k, ps in TEST.items()}

# Global mean across all train prompts (to remove anisotropy)
all_train = np.concatenate(list(train_h.values()), axis=0)
mu_global = np.mean(all_train, axis=0)

# Contrastive directions v_D = unit(mean(h_D) - mean(h_others + h_OOD))
dirs = {}
for d in ["A", "B", "C"]:
    others = np.concatenate([train_h[k] for k in train_h if k != d], axis=0)
    v = unit(np.mean(train_h[d], axis=0) - np.mean(others, axis=0))
    dirs[d] = v
    with open(os.path.join(OUT_DIR, f"v_{d}.bin"), "wb") as f:
        f.write(struct.pack("<1536d", *v.tolist()))

with open(os.path.join(OUT_DIR, "mu_global.bin"), "wb") as f:
    f.write(struct.pack("<1536d", *mu_global.tolist()))

print("\n=== Cosine similarity of v_D pairs ===")
for i in ["A", "B", "C"]:
    print(f"  {i}: " + "  ".join(f"{j}={np.dot(dirs[i], dirs[j]):+.4f}" for j in ["A", "B", "C"]))

def eval_gating(centered: bool):
    label = "CENTERED (h - mu_global)" if centered else "RAW (h)"
    print(f"\n=== GATING ON HELD-OUT TEST: {label} ===")
    print(f"{'True':<5} {'#':<2} {'cos_A':>8} {'cos_B':>8} {'cos_C':>8} {'pred':>5} {'margin':>8}  prompt")
    scores_in = []
    scores_out = []
    correct_3way = 0
    total_3way = 0
    for k in ["A", "B", "C", "OOD"]:
        for i, p in enumerate(TEST[k]):
            h = test_h[k][i]
            hv = unit(h - mu_global) if centered else unit(h)
            cs = {d: float(np.dot(hv, dirs[d])) for d in ["A", "B", "C"]}
            best_d = max(cs, key=cs.get)
            sorted_vals = sorted(cs.values(), reverse=True)
            margin = sorted_vals[0] - sorted_vals[1]
            if k in ["A", "B", "C"]:
                total_3way += 1
                if best_d == k:
                    correct_3way += 1
                scores_in.append(cs[k])
                for od in ["A", "B", "C"]:
                    if od != k:
                        scores_out.append(cs[od])
            else:
                for od in ["A", "B", "C"]:
                    scores_out.append(cs[od])
            print(f"{k:<5} {i:<2} {cs['A']:+8.4f} {cs['B']:+8.4f} {cs['C']:+8.4f} {best_d:>5} {margin:+8.4f}  {p[:45]}")
    print(f"3-way domain accuracy (A/B/C): {correct_3way}/{total_3way} ({100.0*correct_3way/total_3way:.1f}%)")
    print(f"In-domain cos:  min={min(scores_in):+.4f} mean={np.mean(scores_in):+.4f} max={max(scores_in):+.4f}")
    print(f"Out/Cross cos:  min={min(scores_out):+.4f} mean={np.mean(scores_out):+.4f} max={max(scores_out):+.4f}")
    # Best threshold for in-domain vs out/cross binary gating
    best_acc, best_th = 0.0, 0.0
    for th in np.linspace(min(scores_out), max(scores_in), 200):
        tp = sum(1 for s in scores_in if s >= th)
        tn = sum(1 for s in scores_out if s < th)
        acc = (tp + tn) / (len(scores_in) + len(scores_out))
        if acc > best_acc:
            best_acc, best_th = acc, th
    print(f"Best binary In-Domain vs Cross/OOD gating acc: {100*best_acc:.1f}% at threshold={best_th:+.4f}")

eval_gating(centered=False)
eval_gating(centered=True)
