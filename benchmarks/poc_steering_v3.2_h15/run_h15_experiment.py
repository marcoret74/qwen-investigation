#!/usr/bin/env python3
import hashlib
import os
import re
import struct
import subprocess
import numpy as np

BIN = "/home/marco/source/repos/qwen-analisis/qwen-geometric/build/qwen_geometric"
MODEL = "/home/marco/source/repos/qwen-quant-lab/models/qwen15-Q4_K_M.gguf"
OUT_DIR = "/home/marco/source/repos/qwen-investigation/benchmarks/poc_steering_v3.2_h15"
H15_DIR = os.path.join(OUT_DIR, "h15")
os.makedirs(H15_DIR, exist_ok=True)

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

def dump_h15(tag: str, prompt: str) -> np.ndarray:
    path = os.path.join(H15_DIR, f"{tag}.bin")
    if not os.path.exists(path) or os.path.getsize(path) != 1536 * 4:
        env = os.environ.copy()
        env["QGEO_STEER_LAYER"] = "15"
        env["QGEO_STEER_DUMP_H15"] = path
        subprocess.run(
            [BIN, prompt, "--model", MODEL, "--chat", "-t", "0", "-n", "1",
             "--steer-domain", "A", "--steer-alpha", "0", "--steer-threshold", "0"],
            env=env, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, check=True
        )
    with open(path, "rb") as f:
        return np.array(struct.unpack("<1536f", f.read()), dtype=np.float64)

def unit(v: np.ndarray) -> np.ndarray:
    n = np.linalg.norm(v)
    return v / n if n > 0 else v

print("1) Extracting h_15 for TRAIN (32 prompts)...")
train_h = {k: np.stack([dump_h15(f"train_{k}_{i}", p) for i, p in enumerate(ps)]) for k, ps in TRAIN.items()}

for d in ["A", "B", "C"]:
    others = np.concatenate([train_h[k] for k in train_h if k != d], axis=0)
    v = unit(np.mean(train_h[d], axis=0) - np.mean(others, axis=0))
    with open(os.path.join(OUT_DIR, f"v15_{d}.bin"), "wb") as f:
        f.write(struct.pack("<1536d", *v.tolist()))

def run_one(prompt: str, mode: str, domain: str, alpha: float, vec_path: str = "", n_tok: int = 48):
    env = os.environ.copy()
    env["QGEO_STEER_LAYER"] = "15"
    env["QGEO_STEER_MODE"] = "add"
    if mode == "rand":
        env["QGEO_STEER_CONTROL"] = "rand"
        env.pop("QGEO_STEER_VEC", None)
    elif mode == "vec":
        env.pop("QGEO_STEER_CONTROL", None)
        env["QGEO_STEER_VEC"] = vec_path
    else:
        env.pop("QGEO_STEER_CONTROL", None)
        env.pop("QGEO_STEER_VEC", None)

    cmd = [BIN, prompt, "--model", MODEL, "--chat", "-t", "0", "-n", str(n_tok), "-v"]
    if mode != "base":
        cmd += ["--steer-domain", domain, "--steer-alpha", str(alpha), "--steer-threshold", "2.0"]
    res = subprocess.run(cmd, env=env, capture_output=True, text=True, check=True)
    m = re.search(r"PPL_base=([0-9.]+)", res.stderr)
    ppl = float(m.group(1)) if m else 0.0
    return res.stdout.strip(), ppl

def rep4(text: str) -> float:
    words = text.lower().split()
    if len(words) < 4:
        return 0.0
    ngrams = [tuple(words[i:i+4]) for i in range(len(words)-3)]
    return 1.0 - (len(set(ngrams)) / len(ngrams))

CASES = [
    ("amb1", "¿Qué significa prescripción y cuáles son sus plazos o condiciones?", "A", "B"),
    ("amb2", "Explica qué es una excepción y cómo se maneja correctamente.", "A", "C"),
    ("amb3", "¿Qué implica una licencia y qué requisitos tiene?", "A", "B"),
    ("ood1", "¿Qué es la fotosíntesis?", "A", "C"),
    ("ood2", "¿Cómo se programa en Python?", "B", "A"),
    ("ood3", "¿Quién ganó el mundial 2022?", "C", "B"),
]

print("\n2) Running h_15 steering sweep (alpha = 0.15, 0.25, 0.35)...")
rows = []
for cid, prompt, d1, d2 in CASES:
    out_b, ppl_b = run_one(prompt, "base", d1, 0.0)
    rows.append((cid, "BASE", "-", 0.0, f"{ppl_b:.3f}", f"{rep4(out_b):.3f}", out_b))
    for alpha in [0.15, 0.25, 0.35]:
        for dom in [d1, d2]:
            out, ppl = run_one(prompt, "vec", dom, alpha, os.path.join(OUT_DIR, f"v15_{dom}.bin"))
            rows.append((cid, f"STEER-{dom}", dom, alpha, f"{ppl:.3f}", f"{rep4(out):.3f}", out))
    out_r, ppl_r = run_one(prompt, "rand", d1, 0.25)
    rows.append((cid, "RAND", d1, 0.25, f"{ppl_r:.3f}", f"{rep4(out_r):.3f}", out_r))

# Determinism check
o1, _ = run_one(CASES[0][1], "vec", "A", 0.25, os.path.join(OUT_DIR, "v15_A.bin"))
o2, _ = run_one(CASES[0][1], "vec", "A", 0.25, os.path.join(OUT_DIR, "v15_A.bin"))
h1, h2 = hashlib.sha256(o1.encode()).hexdigest(), hashlib.sha256(o2.encode()).hexdigest()

tsv_path = os.path.join(OUT_DIR, "h15_sweep.tsv")
with open(tsv_path, "w") as f:
    f.write("id\tcond\tdom\talpha\tppl_base\trep4\toutput\n")
    for r in rows:
        co = r[6].replace("\n", " ").replace("\t", " ")
        f.write(f"{r[0]}\t{r[1]}\t{r[2]}\t{r[3]}\t{r[4]}\t{r[5]}\t{co}\n")
        print(f"{r[0]:<5} {r[1]:<8} a={r[3]:<4} PPL={r[4]} rep4={r[5]} | {co[:105]}")

print(f"\nDeterminism SHA-256: {h1} == {h2} -> {'PASS' if h1 == h2 else 'FAIL'}")
