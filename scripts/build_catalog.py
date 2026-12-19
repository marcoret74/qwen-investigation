#!/usr/bin/env python3
"""Generador de tablas SGGATE31 (OodGate) y SGCACH17 (SemanticCache int8) desde un JSON."""
import argparse
import json
import os
import struct
import subprocess
import tempfile
import numpy as np

DEFAULT_BIN = "/home/marco/source/repos/qwen-analisis/qwen-geometric/build/qwen_geometric"
DEFAULT_MODEL = "/home/marco/source/repos/qwen-quant-lab/models/qwen15-Q4_K_M.gguf"


def unit(v: np.ndarray) -> np.ndarray:
    n = np.linalg.norm(v)
    return v / n if n > 0 else v


def extract_h0(bin_path: str, model_path: str, prompt: str, tmp_dir: str, idx: int) -> np.ndarray:
    out_bin = os.path.join(tmp_dir, f"h0_{idx}.bin")
    env = os.environ.copy()
    env["QGEO_STEER_DUMP_H0"] = out_bin
    subprocess.run(
        [bin_path, prompt, "--model", model_path, "--chat", "-t", "0", "-n", "1",
         "--steer-domain", "A", "--steer-alpha", "0", "--steer-threshold", "0"],
        env=env, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, check=True,
    )
    with open(out_bin, "rb") as f:
        raw = f.read()
    if not raw or len(raw) % 4 != 0:
        raise SystemExit(f"h_0 invalido ({len(raw)} bytes) para: {prompt[:50]}")
    dim = len(raw) // 4  # dinámico: 1536, 896, 2048, ...
    return np.array(struct.unpack(f"<{dim}f", raw), dtype=np.float64)


def utf8_trunc(s: str, max_bytes: int) -> bytes:
    b = s.encode("utf-8")
    if len(b) <= max_bytes:
        return b
    return b[:max_bytes].decode("utf-8", errors="ignore").encode("utf-8")


def main():
    ap = argparse.ArgumentParser(description="Construye sg_gate.bin y sg_cache.bin desde un JSON.")
    ap.add_argument("config", help="Ruta al archivo JSON de configuracion")
    ap.add_argument("--out-gate", default="sg_gate.bin", help="Salida SGGATE31")
    ap.add_argument("--out-cache", default="sg_cache.bin", help="Salida SGCACH17")
    ap.add_argument("--bin", default=os.environ.get("QGEO_BIN", DEFAULT_BIN))
    ap.add_argument("--model", default=os.environ.get("QGEO_MODEL", DEFAULT_MODEL))
    args = ap.parse_args()

    with open(args.config, encoding="utf-8") as f:
        cfg = json.load(f)

    domains = cfg.get("domains", {})
    ood_prompts = cfg.get("ood_prompts", [])
    cache_entries = cfg.get("cache_entries", [])

    if not domains:
        raise SystemExit("Error: 'domains' no puede estar vacio en el JSON")

    with tempfile.TemporaryDirectory() as tmp:
        idx = 0
        dom_h = {}
        all_h = []
        for code, info in domains.items():
            vecs = []
            for p in info["prompts"]:
                h = extract_h0(args.bin, args.model, p, tmp, idx)
                idx += 1
                vecs.append(h)
                all_h.append(h)
            dom_h[code] = np.stack(vecs)

        ood_h = []
        for p in ood_prompts:
            h = extract_h0(args.bin, args.model, p, tmp, idx)
            idx += 1
            ood_h.append(h)
            all_h.append(h)

        mu_global = np.mean(np.stack(all_h), axis=0)
        dim = int(mu_global.shape[0])

        # Write SGGATE31
        os.makedirs(os.path.dirname(os.path.abspath(args.out_gate)), exist_ok=True)
        with open(args.out_gate, "wb") as f:
            f.write(b"SGGATE31")
            f.write(struct.pack("<II", dim, len(domains)))
            f.write(struct.pack(f"<{dim}d", *mu_global.tolist()))
            for code, info in domains.items():
                others = [dom_h[k] for k in domains if k != code]
                if ood_h:
                    others.append(np.stack(ood_h))
                bg = np.mean(np.concatenate(others, axis=0), axis=0) if others else mu_global
                v = unit(np.mean(dom_h[code], axis=0) - bg)
                f.write(utf8_trunc(code, 16).ljust(16, b"\x00"))
                f.write(utf8_trunc(info.get("label", code), 64).ljust(64, b"\x00"))
                f.write(struct.pack(f"<{dim}d", *v.tolist()))
        print(f"[ok] Gate escrito: {args.out_gate} ({os.path.getsize(args.out_gate)} bytes)")

        # Write SGCACH16 (vectores unitarios cuantizados int8 + escala)
        if cache_entries:
            os.makedirs(os.path.dirname(os.path.abspath(args.out_cache)), exist_ok=True)
            with open(args.out_cache, "wb") as f:
                f.write(b"SGCACH17")
                f.write(struct.pack("<II", dim, len(cache_entries)))
                f.write(struct.pack(f"<{dim}d", *mu_global.tolist()))
                for entry in cache_entries:
                    h = extract_h0(args.bin, args.model, entry["prompt"], tmp, idx)
                    idx += 1
                    if len(h) != dim:
                        raise SystemExit("dim inconsistente entre prompts del catalogo")
                    v = unit(h - mu_global)
                    scale = float(np.max(np.abs(v))) / 127.0 if np.max(np.abs(v)) > 0 else 1.0
                    q = np.clip(np.round(v / scale), -127, 127).astype(np.int8)
                    rb = entry["response"].encode("utf-8")
                    pb = entry["prompt"].encode("utf-8")
                    if len(pb) > 65536:
                        raise SystemExit(f"prompt demasiado largo en cache: {entry['id']}")
                    if len(rb) > (1 << 20):
                        raise SystemExit(f"response demasiado larga en cache: {entry['id']}")
                    f.write(utf8_trunc(entry["id"], 32).ljust(32, b"\x00"))
                    f.write(struct.pack("<I", len(pb)))
                    f.write(pb)
                    f.write(q.tobytes())
                    f.write(struct.pack("<d", scale))
                    f.write(struct.pack("<I", len(rb)))
                    f.write(rb)
            print(f"[ok] Cache escrita: {args.out_cache} ({os.path.getsize(args.out_cache)} bytes)")


if __name__ == "__main__":
    main()
