#!/usr/bin/env python3
"""A/B intercalado Fase A: prefill chat, Q4_K_M + QGEO_TIE_EMBED=1, ctx 256."""
import os, re, subprocess, statistics as st, itertools, hashlib
BIN="/home/marco/source/repos/qwen-analisis/qwen-geometric/build/qwen_geometric"
MODEL="/home/marco/source/repos/qwen-quant-lab/models/qwen15-Q4_K_M.gguf"
P="Explícame cómo funciona un contrato de trabajo en Chile"
CONFIGS=[("b32_t8",{"QGEO_PREFILL_BATCH":"32","QGEO_THREADS":"8"}),
         ("b64_t8",{"QGEO_PREFILL_BATCH":"64","QGEO_THREADS":"8"}),
         ("b32_t4",{"QGEO_PREFILL_BATCH":"32","QGEO_THREADS":"4"}),
         ("b64_t4",{"QGEO_PREFILL_BATCH":"64","QGEO_THREADS":"4"})]
ROUNDS=5
def run(envx):
    env=os.environ.copy(); env["QGEO_TIE_EMBED"]="1"; env.update(envx)
    r=subprocess.run([BIN,P,"--model",MODEL,"--chat","--ctx","256","-t","0","-n","1","-v"],env=env,capture_output=True,text=True)
    g=lambda pat: float(re.search(pat,r.stderr).group(1)) if re.search(pat,r.stderr) else None
    return {"prefill":g(r"\[prefill\]\s+([0-9.]+) ms"),"qkv":g(r"qkv=([0-9.]+) ms"),
            "attn":g(r"attn=([0-9.]+) ms"),"ffn":g(r"ffn=([0-9.]+) ms"),
            "ppl":g(r"PPL_base=([0-9.]+)"),"hash":hashlib.sha256(r.stdout.encode()).hexdigest()[:12]}
# warmup
run({})
res={k:[] for k,_ in CONFIGS}
for rnd in range(ROUNDS):
    order=CONFIGS if rnd%2==0 else list(reversed(CONFIGS))
    for k,e in order:
        res[k].append(run(e))
for k,_ in CONFIGS:
    xs=res[k]
    print(f"{k}: prefill med={st.median([x['prefill'] for x in xs]):.1f} min={min(x['prefill'] for x in xs):.1f}  "
          f"qkv={st.median([x['qkv'] for x in xs]):.1f} attn={st.median([x['attn'] for x in xs]):.1f} ffn={st.median([x['ffn'] for x in xs]):.1f} ppl={xs[0]['ppl']} hash={xs[0]['hash']} runs={[round(x['prefill'],1) for x in xs]}")
