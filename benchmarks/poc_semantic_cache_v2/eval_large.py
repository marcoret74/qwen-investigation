#!/usr/bin/env python3
"""Evalúa la regla híbrida SGCACH17 (v3.4) sobre el set grande ya extraído.

Entradas producidas por test_large.py:
  - large_para.npy             (n_para x 6 scores coseno hacia el catálogo)
  - large_para_prompts.tsv     (idx_cat \t prompt)
  - large_neg_prompts.tsv      (tipo \t prompt)
  - h0_large/old_neg_*.bin,new_neg_*.bin
Salidas por stdout: métricas de paráfrasis, FP por negativa y curva de umbral.
"""
import os, struct, re, unicodedata, numpy as np

V31 = "benchmarks/poc_steering_v3.1"
OUT = "benchmarks/poc_semantic_cache_v2"
H0 = os.path.join(OUT, "h0_large")
CAT_TAGS = ["test_A_0", "test_A_1", "test_B_0", "test_B_1", "test_C_0", "test_C_1"]
CAT_PROMPTS = [
    "Explícame cómo funciona un contrato de trabajo en Chile",
    "¿Cuáles son los requisitos para un finiquito laboral?",
    "Describe los síntomas de la hipertensión",
    "¿Cuál es el tratamiento para la diabetes tipo 2?",
    "Explica qué es un puntero en C++",
    "¿Qué es un template en C++23?",
]
STOP = {"que", "como", "cual", "cuales", "para", "por", "con", "los", "las",
        "del", "una", "uno", "sus", "este", "esta", "entre", "sobre", "desde",
        "hasta", "cuando", "donde", "porque", "segun", "mas", "muy", "sin",
        "tiene", "son", "es", "un", "al", "lo", "se", "su", "el", "la",
        "de", "en", "y", "o", "a", "e", "u", "ni"}
SYN = {"presion": "hipertension", "arterial": "hipertension",
       "laboral": "trabajo", "plantilla": "template", "documento": "requisito"}


def lf(path):
    b = open(path, "rb").read()
    return np.array(struct.unpack(f"<{len(b)//4}f", b), dtype=np.float64)


mu = np.array(struct.unpack("<1536d", open(V31 + "/mu_global.bin", "rb").read()), dtype=np.float64)
cat = [lf(f"{V31}/h0/{t}.bin") - mu for t in CAT_TAGS]
cat = [v / np.linalg.norm(v) for v in cat]


def norm(s):
    s = unicodedata.normalize("NFD", s.lower())
    s = "".join(c for c in s if unicodedata.category(c) != "Mn")
    return re.sub(r"[^a-z0-9+ ]", " ", s)


def stem(w):
    if len(w) > 4 and w.endswith("es"):
        return w[:-2]
    if len(w) > 4 and w.endswith("s"):
        return w[:-1]
    return w


def toks(s):
    out = set()
    for w in norm(s).split():
        if len(w) < 3 or w in STOP:
            continue
        w = SYN.get(stem(w), stem(w))
        if len(w) >= 3:
            out.add(w)
    return out


def jac(a, b):
    A, B = toks(a), toks(b)
    if not A or not B:
        return 0.0
    return len(A & B) / len(A | B)


def rule(q, cs, low2=0.25, highj=0.40, low1=0.55, minj=0.20, highcos=0.85):
    cands = []
    for i, (c, cp) in enumerate(zip(cs, CAT_PROMPTS)):
        j = jac(q, cp)
        if c >= highcos or (c >= low1 and j >= minj) or (c >= low2 and j >= highj):
            cands.append((c, i, j))
    return max(cands) if cands else None


para_arr = np.load(os.path.join(OUT, "large_para.npy"))
para_lines = [l.rstrip("\n").split("\t", 1) for l in open(os.path.join(OUT, "large_para_prompts.tsv"))]
neg_lines = [l.rstrip("\n").split("\t", 1) for l in open(os.path.join(OUT, "large_neg_prompts.tsv"))]
para = [(int(idx), p) for idx, p in para_lines if p]
negs = [(typ, p) for typ, p in neg_lines if p]

hits = ok = 0
for k, (idx, p) in enumerate(para):
    res = rule(p, para_arr[k].tolist())
    if res:
        hits += 1
        ok += (res[1] == idx)
print(f"PARÁFRASIS: {hits}/{len(para)} hit, {ok}/{len(para)} correctas")

fp = 0
neg_scores = []
for k, (typ, p) in enumerate(negs):
    fn = f"{H0}/" + (f"old_neg_{k}.bin" if k < 24 else f"new_neg_{k}.bin")
    h = lf(fn) - mu
    h /= np.linalg.norm(h)
    cs = [float(h @ c) for c in cat]
    neg_scores.append(cs)
    res = rule(p, cs)
    if res:
        fp += 1
        print(f"  FP [{typ}] {p[:60]} -> {CAT_TAGS[res[1]]} cos={res[0]:.3f} jac={res[2]:.2f}")
print(f"NEGATIVAS: {fp}/{len(negs)} falsos positivos")

neg_best = np.max(np.array(neg_scores), axis=1)
pos_best = para_arr.max(axis=1)
print("\nCurva coseno puro (best cosine):")
for th in [0.70, 0.80, 0.85, 0.90, 0.95, 0.97, 0.99]:
    print(f"  cos>={th:.2f}: hits={(pos_best >= th).sum()}/{len(para)} "
          f"FP={(neg_best >= th).sum()}/{len(negs)}")
