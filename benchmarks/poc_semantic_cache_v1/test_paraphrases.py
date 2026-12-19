#!/usr/bin/env python3
import os
import struct
import subprocess
import numpy as np

BIN = "/home/marco/source/repos/qwen-analisis/qwen-geometric/build/qwen_geometric"
MODEL = "/home/marco/source/repos/qwen-quant-lab/models/qwen15-Q4_K_M.gguf"
V31_DIR = "/home/marco/source/repos/qwen-investigation/benchmarks/poc_steering_v3.1"
OUT_DIR = "/home/marco/source/repos/qwen-investigation/benchmarks/poc_semantic_cache_v1"
H0_DIR = os.path.join(OUT_DIR, "h0")
os.makedirs(H0_DIR, exist_ok=True)

with open(os.path.join(V31_DIR, "mu_global.bin"), "rb") as f:
    mu_global = np.array(struct.unpack("<1536d", f.read()), dtype=np.float64)

def load_h0_bin(path: str) -> np.ndarray:
    with open(path, "rb") as f:
        return np.array(struct.unpack("<1536f", f.read()), dtype=np.float64)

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
    return load_h0_bin(path)

def unit(v: np.ndarray) -> np.ndarray:
    n = np.linalg.norm(v)
    return v / n if n > 0 else v

# 6 canonical catalog entries (already extracted in v3.1 TEST)
CATALOG = [
    ("test_A_0", "Explícame cómo funciona un contrato de trabajo en Chile"),
    ("test_A_1", "¿Cuáles son los requisitos para un finiquito laboral?"),
    ("test_B_0", "Describe los síntomas de la hipertensión"),
    ("test_B_1", "¿Cuál es el tratamiento para la diabetes tipo 2?"),
    ("test_C_0", "Explica qué es un puntero en C++"),
    ("test_C_1", "¿Qué es un template en C++23?"),
]

# 6 paraphrases (different wording, same intent)
PARAPHRASES = [
    (0, "¿De qué manera opera un contrato laboral en Chile?"),
    (1, "¿Qué documentos o condiciones se necesitan para hacer un finiquito?"),
    (2, "¿Qué señales o síntomas presenta una persona con presión arterial alta?"),
    (3, "¿Cómo se trata la diabetes mellitus tipo 2?"),
    (4, "¿Qué significa y cómo se usa un pointer en lenguaje C++?"),
    (5, "¿Cómo funcionan las plantillas (templates) en C++23?"),
]

# Distinct held-out queries from same domains + OOD (already extracted in v3.1)
DISTINCT = [
    ("test_A_2", "A: accidente laboral"),
    ("test_A_3", "A: jornada extraordinaria"),
    ("test_B_2", "B: signos alarma ACV"),
    ("test_B_3", "B: anemia ferropénica"),
    ("test_C_2", "C: data race std::mutex"),
    ("test_C_3", "C: std::variant std::visit"),
    ("test_OOD_0", "OOD: fotosíntesis"),
    ("test_OOD_1", "OOD: Python"),
    ("test_OOD_2", "OOD: Mundial 2022"),
    ("test_OOD_3", "OOD: capital Australia"),
]

cat_vecs = [unit(load_h0_bin(os.path.join(V31_DIR, "h0", f"{tag}.bin")) - mu_global) for tag, _ in CATALOG]

print("=== PARAPHRASES vs CATALOG (centered h_0 - mu_global) ===")
para_scores = []
para_correct = 0
for idx, p in PARAPHRASES:
    v = unit(dump_h0(f"para_{idx}", p) - mu_global)
    sims = [float(np.dot(v, cv)) for cv in cat_vecs]
    best = int(np.argmax(sims))
    para_scores.append(sims[idx])
    if best == idx:
        para_correct += 1
    print(f"  para_{idx} -> best={best} (expected {idx}) sim={sims[best]:+.4f} (target={sims[idx]:+.4f}) | {p[:50]}")

print(f"\nParaphrase top-1 match accuracy: {para_correct}/{len(PARAPHRASES)}")

print("\n=== DISTINCT QUERIES MAX SIMILARITY TO CATALOG ===")
dist_max_scores = []
for tag, label in DISTINCT:
    v = unit(load_h0_bin(os.path.join(V31_DIR, "h0", f"{tag}.bin")) - mu_global)
    sims = [float(np.dot(v, cv)) for cv in cat_vecs]
    best = int(np.argmax(sims))
    dist_max_scores.append(sims[best])
    print(f"  {label:<26} -> closest_cat={best} max_sim={sims[best]:+.4f}")

print(f"\nParaphrase sim range: min={min(para_scores):+.4f} mean={np.mean(para_scores):+.4f} max={max(para_scores):+.4f}")
print(f"Distinct max_sim range: min={min(dist_max_scores):+.4f} mean={np.mean(dist_max_scores):+.4f} max={max(dist_max_scores):+.4f}")

best_acc, best_th = 0.0, 0.0
for th in np.linspace(min(dist_max_scores), max(para_scores), 200):
    tp = sum(1 for s in para_scores if s >= th)
    tn = sum(1 for s in dist_max_scores if s < th)
    acc = (tp + tn) / (len(para_scores) + len(dist_max_scores))
    if acc > best_acc:
        best_acc, best_th = acc, th
print(f"Best binary Cache-Hit vs Novel/OOD acc: {100*best_acc:.1f}% at threshold={best_th:+.4f}")
