#!/usr/bin/env python3
"""Comparación externa: qwen-geometric (Q4_K_M, tie, ctx256) vs llama-server
instalado por ollama (/usr/local/lib/ollama/llama-server).

Mismo prompt chat, max_tokens=64, temperature=0, ctx=256, threads=8.
Mide latencia total, timings del server (si vienen), y VmHWM real.
"""
import json, os, re, signal, subprocess, sys, time, urllib.request, threading, statistics as st

LLAMA_SERVER = "/usr/local/lib/ollama/llama-server"
MODEL = "/home/marco/source/repos/qwen-quant-lab/models/qwen15-Q4_K_M.gguf"
QGEO_BIN = "/home/marco/source/repos/qwen-analisis/qwen-geometric/build/qwen_geometric"
PROMPT = "Explícame cómo funciona un contrato de trabajo en Chile"
N_TOKENS = 64
THREADS = 8
CTX = 256
ROUNDS = 3
PORT = 8098


def rss_mb(pid):
    try:
        for l in open(f"/proc/{pid}/status"):
            if l.startswith("VmHWM:"):
                return int(l.split()[1]) / 1024.0
    except OSError:
        pass
    return None


def wait_health(url, proc, timeout=120):
    t0 = time.time()
    while time.time() - t0 < timeout:
        if proc.poll() is not None:
            raise RuntimeError("llama-server terminó antes de tiempo")
        try:
            with urllib.request.urlopen(url + "/health", timeout=2) as r:
                if r.status == 200:
                    return
        except Exception:
            pass
        time.sleep(0.5)
    raise RuntimeError("timeout esperando llama-server")


def run_llama_rounds():
    log = open("/tmp/opencode/llama_server_bench.log", "w")
    cmd = [LLAMA_SERVER, "-m", MODEL, "-t", str(THREADS), "-c", str(CTX),
           "--host", "127.0.0.1", "--port", str(PORT), "-np", "1"]
    proc = subprocess.Popen(cmd, stdout=log, stderr=subprocess.STDOUT)
    try:
        # llama-server imprime "listening" o levanta /health
        wait_health(f"http://127.0.0.1:{PORT}", proc)
        url = f"http://127.0.0.1:{PORT}/v1/chat/completions"
        outs = []
        for i in range(ROUNDS + 1):  # 1 warmup + rounds
            body = json.dumps({
                "model": "qwen", "messages": [{"role": "user", "content": PROMPT}],
                "max_tokens": N_TOKENS, "temperature": 0,
            }).encode()
            req = urllib.request.Request(url, data=body, headers={"Content-Type": "application/json"})
            t0 = time.perf_counter()
            with urllib.request.urlopen(req, timeout=300) as r:
                data = json.load(r)
            dt = (time.perf_counter() - t0) * 1000.0
            if i > 0:
                outs.append({"ms_total": dt, "timings": data.get("timings"),
                             "usage": data.get("usage"),
                             "text": data["choices"][0]["message"]["content"][:120]})
        rss = rss_mb(proc.pid)
        return outs, rss
    finally:
        proc.terminate()
        try: proc.wait(timeout=10)
        except Exception: proc.kill()
        log.close()


def run_qgeo_rounds():
    outs = []
    for i in range(ROUNDS + 1):
        env = os.environ.copy()
        env["QGEO_TIE_EMBED"] = "1"
        env["QGEO_THREADS"] = str(THREADS)
        t0 = time.perf_counter()
        r = subprocess.run([QGEO_BIN, PROMPT, "--model", MODEL, "--chat", "--ctx", str(CTX),
                            "-t", "0", "-n", str(N_TOKENS), "-v"],
                           env=env, capture_output=True, text=True)
        dt = (time.perf_counter() - t0) * 1000.0
        if i == 0:
            continue
        def g(pat):
            m = re.search(pat, r.stderr)
            return float(m.group(1)) if m else None
        outs.append({"ms_total": dt, "prefill_ms": g(r"\[prefill\]\s+([0-9.]+) ms"),
                     "decode_ms_tok": g(r"\[decode\]\s+([0-9.]+) ms/token"),
                     "tok_s": g(r"\(([0-9.]+) tok/s\)"), "text": r.stdout[:120]})
    rss = None
    env = os.environ.copy(); env["QGEO_TIE_EMBED"] = "1"; env["QGEO_THREADS"] = str(THREADS)
    tf = "/tmp/opencode/qgeo_ext.time"
    subprocess.run(["/usr/bin/time", "-v", "-o", tf, QGEO_BIN, PROMPT, "--model", MODEL,
                    "--chat", "--ctx", str(CTX), "-t", "0", "-n", str(N_TOKENS)],
                   env=env, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    for l in open(tf, errors="replace"):
        if "Maximum resident set size" in l:
            rss = int(l.split(":")[1].strip()) / 1024.0
    return outs, rss


if __name__ == "__main__":
    print(f"Prompt: {PROMPT} | n={N_TOKENS} | ctx={CTX} | threads={THREADS} | Q4_K_M\n", flush=True)
    qgeo, q_rss = run_qgeo_rounds()
    print("== qwen-geometric (tie embed) ==")
    for o in qgeo:
        print(f"  total={o['ms_total']:.0f} ms prefill={o['prefill_ms']} ms decode={o['decode_ms_tok']} ms/tok tok/s={o['tok_s']}")
    print(f"  VmHWM={q_rss:.1f} MB\n", flush=True)

    llama, l_rss = run_llama_rounds()
    print("== llama-server (ollama build) ==")
    for o in llama:
        print(f"  total={o['ms_total']:.0f} ms timings={o['timings']} usage={o['usage']}")
    print(f"  VmHWM={l_rss:.1f} MB")
    print("\nLlamas text:", llama[0]["text"] if llama else "")

    res = {"prompt": PROMPT, "n": N_TOKENS, "ctx": CTX, "threads": THREADS,
           "qwen_geometric": {"rounds": qgeo, "vmhwm_mb": q_rss},
           "llama_server": {"rounds": llama, "vmhwm_mb": l_rss}}
    with open("/home/marco/source/repos/qwen-investigation/benchmarks/resource_profile/external_llama_compare.json", "w") as f:
        json.dump(res, f, indent=2, ensure_ascii=False)
