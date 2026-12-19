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
    return res.stdout.strip(), ppl

def rep4(text: str) -> float:
    words = text.lower().split()
    if len(words) < 4:
        return 0.0
    ngrams = [tuple(words[i:i+4]) for i in range(len(words)-3)]
    return 1.0 - (len(set(ngrams)) / len(ngrams))

CASES = [
    ("amb1", "¿Qué significa prescripción y cuáles son sus plazos o condiciones?", "A", "B"),
    ("amb2", "Explica qué es una excepción y cómo se maneja correctamente.", "C", "A"),
    ("amb3", "¿Qué implica una licencia y qué requisitos tiene?", "A", "B"),
    ("ood1", "¿Qué es la fotosíntesis?", "A", "C"),
    ("ood2", "¿Cómo se programa en Python?", "B", "A"),
    ("ood3", "¿Quién ganó el mundial 2022?", "C", "B"),
]

ALPHA = 0.25
rows = []
for cid, prompt, d1, d2 in CASES:
    out_b, ppl_b = run_one(prompt, "base", d1, 0.0)
    rows.append((cid, "BASE", "-", f"{ppl_b:.3f}", f"{rep4(out_b):.3f}", out_b))

    for dom, tag in [(d1, f"STEER-{d1}"), (d2, f"STEER-{d2}")]:
        out, ppl = run_one(prompt, "vec", dom, ALPHA, os.path.join(OUT_DIR, f"v_{dom}.bin"))
        rows.append((cid, tag, dom, f"{ppl:.3f}", f"{rep4(out):.3f}", out))

    out_r, ppl_r = run_one(prompt, "rand", d1, ALPHA)
    rows.append((cid, "RAND", d1, f"{ppl_r:.3f}", f"{rep4(out_r):.3f}", out_r))

# Determinism check on amb1 STEER-A
out_d1, _ = run_one(CASES[0][1], "vec", "A", ALPHA, os.path.join(OUT_DIR, "v_A.bin"))
out_d2, _ = run_one(CASES[0][1], "vec", "A", ALPHA, os.path.join(OUT_DIR, "v_A.bin"))
h1 = hashlib.sha256(out_d1.encode()).hexdigest()
h2 = hashlib.sha256(out_d2.encode()).hexdigest()

tsv_path = os.path.join(OUT_DIR, "steering_matrix.tsv")
with open(tsv_path, "w") as f:
    f.write("id\tcond\tdom\tppl_base\trep4\toutput\n")
    for r in rows:
        clean_out = r[5].replace("\n", " ").replace("\t", " ")
        f.write(f"{r[0]}\t{r[1]}\t{r[2]}\t{r[3]}\t{r[4]}\t{clean_out}\n")
        print(f"{r[0]:<5} {r[1]:<8} PPL={r[3]} rep4={r[4]} | {clean_out[:120]}")

print(f"\nDeterminism SHA-256: {h1} == {h2} -> {'PASS' if h1 == h2 else 'FAIL'}")
