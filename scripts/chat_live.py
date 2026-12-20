#!/usr/bin/env python3
"""Chat interactivo sobre qwen-geometric con --profile min-resources.

Streaming REAL token a token (--stream-json): los tokens se dibujan a medida
que el motor los genera. Mantiene UN proceso `qwen_geometric --repl-json` vivo
(carga única, caché exacta 0 ms y caché de prefijo KV).

Uso:
  python3 scripts/chat_live.py
  python3 scripts/chat_live.py --n 64 [--ctx 256] [--cps 140] [--no-stream]
Comandos: /exit, /quit, /clear (reinicia proceso)
"""
import argparse, json, os, subprocess, sys, time

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
BIN = os.environ.get("QGEO_BIN", "/home/marco/source/repos/qwen-analisis/qwen-geometric/build/qwen_geometric")
MODEL = os.environ.get("QGEO_MODEL", "/home/marco/source/repos/qwen-quant-lab/models/qwen15-Q4_K_M.gguf")


def typewriter(text, cps=140.0, enabled=True):
    if not enabled:
        print(text)
        return
    delay = 1.0 / max(cps, 1.0)
    try:
        for ch in text:
            sys.stdout.write(ch); sys.stdout.flush()
            if ch not in "\n\r":
                time.sleep(delay)
        if not text.endswith("\n"):
            sys.stdout.write("\n"); sys.stdout.flush()
    except KeyboardInterrupt:
        print("\n" + text)


def stream_chunk(text, cps=140.0, enabled=True):
    if not enabled:
        sys.stdout.write(text); sys.stdout.flush()
        return
    delay = 1.0 / max(cps, 1.0)
    for ch in text:
        sys.stdout.write(ch); sys.stdout.flush()
        if ch not in "\n\r":
            time.sleep(delay)


def start(bin_path, model, n_tokens, threads=None, stream=True, ctx=256):
    env = os.environ.copy()
    env["QGEO_TIE_EMBED"] = env.get("QGEO_TIE_EMBED", "1")
    if threads:
        env["QGEO_THREADS"] = str(threads)
    cmd = [bin_path, "--model", model, "--chat", "--profile", "min-resources",
           "--ctx", str(ctx), "-t", "0", "-n", str(n_tokens), "--repl-json"]
    if stream:
        cmd.append("--stream-json")
    return subprocess.Popen(cmd, stdin=subprocess.PIPE, stdout=subprocess.PIPE,
                            stderr=subprocess.DEVNULL, text=True, bufsize=1, env=env)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("-n", "--n", dest="n", type=int, default=64, help="tokens máximos por respuesta")
    ap.add_argument("--ctx", type=int, default=256,
                    help="contexto en tokens (default 256; se amplía solo si -n es mayor)")
    ap.add_argument("--threads", type=int, default=None)
    ap.add_argument("--model", default=MODEL)
    ap.add_argument("--bin", default=BIN)
    ap.add_argument("--typewriter", choices=["auto", "on", "off"], default="auto",
                    help="animación dentro de cada token (auto: solo en TTY)")
    ap.add_argument("--cps", type=float, default=140.0,
                    help="velocidad de escritura en caracteres/segundo")
    ap.add_argument("--no-stream", action="store_true", help="desactivar streaming real")
    args = ap.parse_args()
    if not os.path.exists(args.model):
        sys.exit(f"Modelo no encontrado: {args.model}")
    if not os.access(args.bin, os.X_OK):
        sys.exit(f"Binario no ejecutable: {args.bin}")
    anim = (args.typewriter == "on") or (args.typewriter == "auto" and sys.stdout.isatty())
    stream = not args.no_stream
    ctx_eff = max(args.ctx, args.n + 64)

    proc = start(args.bin, args.model, args.n, args.threads, stream=stream, ctx=ctx_eff)
    try:
        print("=== Qwen2.5-1.5B Q4_K_M · qwen-geometric · --profile min-resources ===")
        print("Escribe tu prompt. Comandos: /clear /exit   (Ctrl-D sale)")
        while True:
            try:
                q = input("\nTú> ").strip()
            except (EOFError, KeyboardInterrupt):
                print(); break
            if not q:
                continue
            if q in ("/exit", "/quit"):
                break
            if q == "/clear":
                proc.terminate()
                try: proc.wait(timeout=5)
                except Exception: proc.kill()
                proc = start(args.bin, args.model, args.n, args.threads, stream=stream, ctx=ctx_eff)
                print("(sesión reiniciada)")
                continue
            t0 = time.perf_counter()
            try:
                proc.stdin.write(q + "\n"); proc.stdin.flush()
            except BrokenPipeError:
                print("El motor terminó inesperadamente."); break

            streamed = False
            final = None
            while True:
                line = proc.stdout.readline()
                if not line:
                    break
                try:
                    d = json.loads(line)
                except Exception:
                    continue
                if d.get("event") == "token":
                    txt = d.get("text", "")
                    if txt:
                        if not streamed:
                            print()
                        streamed = True
                        stream_chunk(txt, cps=args.cps, enabled=anim)
                    continue
                final = d
                break
            if final is None:
                print("\nEl motor no devolvió respuesta (¿murió?).")
                break
            dt = (time.perf_counter() - t0) * 1000.0
            dec = final.get("decision", "?")
            lat = final.get("latency_ms", dt)
            resp = final.get("response", "") or ""
            if dec == "ERROR":
                print(f"\n[ERROR · {final.get('error','')}]")
                continue
            if streamed:
                # ya se dibujaron los tokens; cerrar línea y mostrar estado
                if resp and not resp.endswith("\n"):
                    sys.stdout.write("\n")
                print(f"[{dec} · streaming · {lat:.0f} ms]")
            else:
                tag = "CACHÉ EXACTA 0 ms" if dec in ("EXACT_CACHE_HIT", "CACHE_HIT") else f"{lat:.0f} ms"
                print(f"\n[{dec} · {tag}]")
                typewriter(resp or "(sin respuesta)", cps=args.cps, enabled=anim)
    finally:
        try: proc.stdin.close()
        except Exception: pass
        proc.terminate()
        try: proc.wait(timeout=5)
        except Exception: proc.kill()


if __name__ == "__main__":
    main()
