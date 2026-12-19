#!/usr/bin/env python3
"""Evaluación de 50 hechos (capitales) sobre qwen-geometric vía --repl-json.

Mismo protocolo de pregunta/corrección que qwen-quant-lab/scripts/eval_facts.py
pero usando nuestro motor; mide estricta/alias, latencia por hecho y RSS pico.
"""
import importlib.util, json, os, subprocess, sys, time, threading, queue

BIN = "/home/marco/source/repos/qwen-analisis/qwen-geometric/build/qwen_geometric"
DATA = "/home/marco/source/repos/qwen-quant-lab/data/capitales.tsv"
EVALF = "/home/marco/source/repos/qwen-quant-lab/scripts/eval_facts.py"
OUT = "/home/marco/source/repos/qwen-investigation/benchmarks/resource_profile"

spec = importlib.util.spec_from_file_location("eval_facts", EVALF)
ef = importlib.util.module_from_spec(spec); spec.loader.exec_module(ef)

MODELS = [
    ("Q4_K_M_tie", "/home/marco/source/repos/qwen-quant-lab/models/qwen15-Q4_K_M.gguf", {"QGEO_TIE_EMBED": "1"}),
    ("Q3_K_M_tie", "/home/marco/source/repos/qwen-quant-lab/models/qwen15-Q3_K_M.gguf", {"QGEO_TIE_EMBED": "1"}),
    ("Q3_K_S_tie", "/home/marco/source/repos/qwen-investigation/models/qwen15-Q3_K_S.gguf", {"QGEO_TIE_EMBED": "1"}),
    ("Q3_K_S",     "/home/marco/source/repos/qwen-investigation/models/qwen15-Q3_K_S.gguf", {}),
]
MAX_TOKENS = "8"


def eval_model(name, model, envx):
    puntos = ef.leer_hechos(DATA)
    env = os.environ.copy(); env.update(envx)
    env["QGEO_THREADS"] = env.get("QGEO_THREADS", "8")
    timefile = os.path.join(OUT, f"facts_{name}.time.txt")
    cmd = ["/usr/bin/time", "-v", "-o", timefile, BIN, "--model", model,
           "--chat", "--ctx", "256", "-t", "0", "-n", MAX_TOKENS, "--repl-json"]
    proc = subprocess.Popen(cmd, stdin=subprocess.PIPE, stdout=subprocess.PIPE,
                            stderr=subprocess.DEVNULL, text=True, env=env, bufsize=1)
    filas = []
    t_all = time.perf_counter()
    try:
        for pais, capital in puntos:
            pregunta = f"¿Cuál es la capital de {pais}? Responde solo con el nombre de la ciudad."
            t0 = time.perf_counter()
            proc.stdin.write(pregunta + "\n"); proc.stdin.flush()
            line = proc.stdout.readline()
            dt = (time.perf_counter() - t0) * 1000.0
            try:
                d = json.loads(line)
                resp = d.get("response", "").strip()
            except Exception:
                resp = ""
            estricto, alias = ef.acierta(capital, resp)
            filas.append({"pais": pais, "esperado": capital, "respuesta": resp,
                          "estricto": estricto, "alias": alias, "latencia_ms": dt})
    finally:
        proc.stdin.close()
        proc.terminate()
        try: proc.wait(timeout=10)
        except Exception: proc.kill()
    total_ms = (time.perf_counter() - t_all) * 1000.0
    rss = 0
    if os.path.exists(timefile):
        for l in open(timefile, errors="replace"):
            if "Maximum resident set size" in l:
                rss = int(l.split(":")[1].strip()) / 1024.0
    lat = sorted(f["latencia_ms"] for f in filas)
    n = len(filas)
    salida = {
        "name": name, "model": model, "n": n,
        "correct_strict": sum(f["estricto"] for f in filas),
        "correct_alias": sum(f["alias"] for f in filas),
        "accuracy_strict": sum(f["estricto"] for f in filas) / n,
        "accuracy_alias": sum(f["alias"] for f in filas) / n,
        "latency_ms_p50": lat[n // 2], "total_s": total_ms / 1000.0,
        "peak_rss_mb": rss, "per_fact": filas,
    }
    with open(os.path.join(OUT, f"facts_{name}.json"), "w") as f:
        json.dump(salida, f, indent=2, ensure_ascii=False)
    print(f"{name}: estricta {salida['correct_strict']}/{n} | alias {salida['correct_alias']}/{n} | "
          f"p50 {salida['latency_ms_p50']:.0f} ms | total {salida['total_s']:.1f} s | "
          f"RSS {rss:.0f} MB", flush=True)
    return salida


if __name__ == "__main__":
    os.makedirs(OUT, exist_ok=True)
    for name, model, envx in MODELS:
        eval_model(name, model, envx)
