#!/usr/bin/env python3
"""Perfil de recursos Qwen2.5-1.5B-Instruct: Q4_K_M vs Q3_K_M vs Q2_K.

Mide RSS pico real, ms/token decode, tok/s, PPL_base y breakdown
(attn/ffn/logits) con las optimizaciones ya integradas en qwen_geometric
(FFN fusionado + atencion QKV fusionada). Rondas alternadas para reducir
deriva termica.
"""
import os, re, statistics as st, subprocess, sys, tempfile

BIN = "/home/marco/source/repos/qwen-analisis/qwen-geometric/build/qwen_geometric"
MODEL_DIR = "/home/marco/source/repos/qwen-quant-lab/models"
OUT_DIR = "/home/marco/source/repos/qwen-investigation/benchmarks/resource_profile"
PROMPT = "Explícame cómo funciona un contrato de trabajo en Chile"
N_TOKENS = "64"
ROUNDS = 3

MODELS = [
    ("Q4_K_M", os.path.join(MODEL_DIR, "qwen15-Q4_K_M.gguf")),
    ("Q3_K_M", os.path.join(MODEL_DIR, "qwen15-Q3_K_M.gguf")),
    ("Q2_K",   os.path.join(MODEL_DIR, "qwen15-Q2_K.gguf")),
]


def parse_err(err: str) -> dict:
    out = {}
    def g(pat, cast=float):
        m = re.search(pat, err)
        if not m:
            return None
        return cast(m.group(1))
    out["ppl"] = g(r"PPL_base=([0-9.]+)")
    out["decode_ms_tok"] = g(r"\[decode\]\s+([0-9.]+) ms/token")
    out["tok_s"] = g(r"\(([0-9.]+) tok/s\)")
    out["attn_ms"] = g(r"\[attn\]\s+([0-9.]+) ms/tok")
    out["ffn_ms"] = g(r"\[ffn\]\s+([0-9.]+) ms/tok")
    out["logits_ms"] = g(r"\[logits\]\s+([0-9.]+) ms/tok")
    out["ram_model_mb"] = g(r"\[ram\]\s+([0-9.]+) MB")
    out["load_s"] = g(r"\[carga\]\s+([0-9.]+) s")
    out["prefill_ms"] = g(r"\[prefill\]\s+([0-9.]+) ms")
    return out


def run_one(name: str, model: str, round_idx: int) -> dict:
    os.makedirs(OUT_DIR, exist_ok=True)
    tag = f"r{round_idx}_{name}"
    out_path = os.path.join(OUT_DIR, f"{tag}.out.txt")
    err_path = os.path.join(OUT_DIR, f"{tag}.err.txt")
    time_path = os.path.join(OUT_DIR, f"{tag}.time.txt")
    cmd = ["/usr/bin/time", "-v", "-o", time_path, BIN, PROMPT,
           "--model", model, "--chat", "-t", "0", "-n", N_TOKENS, "-v"]
    with open(out_path, "w") as fo, open(err_path, "w") as fe:
        rc = subprocess.run(cmd, stdout=fo, stderr=fe).returncode
    err = open(err_path, encoding="utf-8", errors="replace").read()
    tim = open(time_path, encoding="utf-8", errors="replace").read()
    rec = {"round": round_idx, "model": name, "rc": rc}
    rec.update(parse_err(err))
    m = re.search(r"Maximum resident set size \(kbytes\):\s+(\d+)", tim)
    rec["max_rss_mb"] = int(m.group(1)) / 1024.0 if m else None
    m = re.search(r"Elapsed \(wall clock\) time.*?:\s+([0-9:.]+)", tim)
    rec["wall"] = m.group(1) if m else None
    rec["out_head"] = open(out_path, encoding="utf-8", errors="replace").read().replace("\n", " ")[:120]
    return rec


def main():
    os.makedirs(OUT_DIR, exist_ok=True)
    records = []
    for r in range(1, ROUNDS + 1):
        order = MODELS if (r % 2 == 1) else list(reversed(MODELS))
        for name, path in order:
            if not os.path.exists(path):
                print(f"[skip] {name}: no existe {path}", file=sys.stderr)
                continue
            print(f"[run] round={r} {name}", flush=True)
            rec = run_one(name, path, r)
            print(f"      rc={rec['rc']} rss={rec['max_rss_mb']} MB "
                  f"decode={rec['decode_ms_tok']} ms/tok ppl={rec['ppl']}", flush=True)
            records.append(rec)
    keys = ["round", "model", "rc", "max_rss_mb", "decode_ms_tok", "tok_s", "ppl",
            "attn_ms", "ffn_ms", "logits_ms", "ram_model_mb", "load_s", "prefill_ms", "wall", "out_head"]
    tsv = os.path.join(OUT_DIR, "results.tsv")
    with open(tsv, "w") as f:
        f.write("\t".join(keys) + "\n")
        for rec in records:
            f.write("\t".join(str(rec.get(k, "")) for k in keys) + "\n")
    print("\n=== MEDIANAS POR MODELO ===")
    print(f"{'modelo':<8}{'RSS MB':>9}{'decode ms/tok':>15}{'tok/s':>8}{'PPL':>8}{'attn':>7}{'ffn':>7}{'logits':>7}")
    med = {}
    for name, _ in MODELS:
        rs = [x for x in records if x["model"] == name and x["rc"] == 0]
        if not rs:
            continue
        def medk(k):
            v = [x[k] for x in rs if x.get(k) is not None]
            return st.median(v) if v else float("nan")
        med[name] = {k: medk(k) for k in ["max_rss_mb", "decode_ms_tok", "tok_s", "ppl", "attn_ms", "ffn_ms", "logits_ms"]}
        m = med[name]
        print(f"{name:<8}{m['max_rss_mb']:9.1f}{m['decode_ms_tok']:15.2f}{m['tok_s']:8.2f}{m['ppl']:8.4f}"
              f"{m['attn_ms']:7.2f}{m['ffn_ms']:7.2f}{m['logits_ms']:7.2f}")
    if "Q4_K_M" in med:
        base = med["Q4_K_M"]
        print("\n=== DELTA vs Q4_K_M ===")
        for name in med:
            if name == "Q4_K_M":
                continue
            m = med[name]
            drss = 100.0 * (m["max_rss_mb"] - base["max_rss_mb"]) / base["max_rss_mb"]
            dms = 100.0 * (m["decode_ms_tok"] - base["decode_ms_tok"]) / base["decode_ms_tok"]
            dppl = 100.0 * (m["ppl"] - base["ppl"]) / base["ppl"]
            print(f"{name:<8} RSS {drss:+.1f}%  decode {dms:+.1f}%  PPL {dppl:+.1f}%")
    print(f"\nResultados: {tsv}")


if __name__ == "__main__":
    main()
