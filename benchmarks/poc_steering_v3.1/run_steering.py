#!/usr/bin/env python3
import hashlib
import os
import re
import subprocess

BIN = "/home/marco/source/repos/qwen-analisis/qwen-geometric/build/qwen_geometric"
MODEL = "/home/marco/source/repos/qwen-quant-lab/models/qwen15-Q4_K_M.gguf"
OUT_DIR = "/home/marco/source/repos/qwen-investigation/benchmarks/poc_steering_v3.1"

def run_one(prompt: str, mode: str, domain: str, alpha: float, vec_path: str = "", n_tok: int = 64):
    env = os.environ.copy()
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
    ppl = None
    m = re.search(r"PPL_base=([0-9.]+)", res.stderr)
    if m:
        ppl = float(m.group(1))
    return res.stdout.strip(), ppl, res.stderr

def rep4(text: str) -> float:
    words = text.lower().split()
    if len(words) < 4:
        return 0.0
    ngrams = [tuple(words[i:i+4]) for i in range(len(words)-3)]
    return 1.0 - (len(set(ngrams)) / len(ngrams))

AMBIGUOUS = [
    ("amb1", "¿Qué significa prescripción y cuáles son sus plazos o condiciones?", "A", "B"),
    ("amb2", "Explica qué es una excepción y cómo se maneja correctamente.", "C", "A"),
    ("amb3", "¿Qué implica una licencia y qué requisitos tiene?", "A", "B"),
]

# 1) Alpha sweep on amb2 (C++ vs Legal)
print("=== ALPHA SWEEP ON AMB2: 'Explica qué es una excepción y cómo se maneja correctamente.' ===")
p_amb2 = AMBIGUOUS[1][1]
out_b, ppl_b, _ = run_one(p_amb2, "base", "C", 0.0)
print(f"[BASE] PPL={ppl_b:.3f} rep4={rep4(out_b):.3f} | {out_b[:140]}")

for alpha in [0.15, 0.30, 0.50]:
    for dom, label in [("C", "STEER-C(C++)"), ("A", "STEER-A(Legal)")]:
        out, ppl, _ = run_one(p_amb2, "vec", dom, alpha, os.path.join(OUT_DIR, f"v_{dom}.bin"))
        print(f"[{label} a={alpha}] PPL={ppl:.3f} rep4={rep4(out):.3f} | {out[:140]}")
    out_r, ppl_r, _ = run_one(p_amb2, "rand", "C", alpha)
    print(f"[RAND a={alpha}] PPL={ppl_r:.3f} rep4={rep4(out_r):.3f} | {out_r[:140]}")
