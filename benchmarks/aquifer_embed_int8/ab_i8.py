import subprocess, sys, time, os, statistics as st
sys.path.insert(0,'/home/marco/source/repos/aquifer/tools')
from oracle_qwen import Tokenizer
BASE='/home/marco/source/repos/aquifer/build/generate_aquifer'
I8='/tmp/opencode/aquifer_qembed/generate_aquifer_i8embed'
MODELS=[
 ("qwen05", "/home/marco/aquifer/models/qwen05_affine", "/tmp/opencode/aquifer_qembed/art_qwen05_i8"),
 ("coder15", "/home/marco/source/repos/caudal/build/coder15_affine", "/tmp/opencode/aquifer_qembed/art_coder15_i8"),
]
prompts=[
 "La inteligencia artificial es una disciplina que estudia",
 "En Chile, un contrato de trabajo es un acuerdo",
 "Explica qué es un puntero en C++:",
 "La fotosíntesis es el proceso mediante el cual",
 "The capital of France is Paris and the capital of Spain is",
 "def fibonacci(n):\n    if n <= 1:\n        return n",
 "Los ríos de Chile nacen en la cordillera de",
 "La receta del pastel de choclo lleva",
]
tok=Tokenizer('/home/marco/aquifer/models/qwen05_affine/tokenizer.json')
for key,model,arti in MODELS:
    print(f"=== {key} ===", flush=True)
    def run(binp, art, ids, n=24):
        p=','.join(map(str,ids)); t0=time.perf_counter()
        r=subprocess.run([binp,art,'--prompt',p,'--n',str(n),'--threads','4','--mem-policy','auto'],capture_output=True,text=True,timeout=240)
        dt=time.perf_counter()-t0
        out=None
        for line in r.stdout.splitlines():
            if line.startswith('SEQ0'): out=line.split('SEQ0',1)[1].strip()
        return out,dt,r.returncode
    eq=0; tb=[]; ti=[]; diffs=[]
    for idx,txt in enumerate(prompts):
        ids=tok.encode(txt, allow_special=False)
        if idx==0:
            run(BASE,model,ids,4); run(I8,arti,ids,4)
        order=[('base',BASE,model),('i8',I8,arti)] if idx%2==0 else [('i8',I8,arti),('base',BASE,model)]
        outs={}
        for name,b,a in order:
            out,dt,rc=run(b,a,ids,32)
            outs[name]=out
            (tb if name=='base' else ti).append(dt)
        same=outs['base']==outs['i8']; eq+=same
        if not same: diffs.append((idx,txt,outs['base'],outs['i8']))
        print(f"  [{idx}] {'IDENTICO' if same else 'DIFIERE'}  {tb[-1]:.2f}s/{ti[-1]:.2f}s", flush=True)
    print(f"  Exact match {eq}/{len(prompts)}  mean base={st.mean(tb):.2f}s i8={st.mean(ti):.2f}s", flush=True)
    for idx,txt,b,q in diffs:
        print("  DIFF", idx, txt); print("   base:", b[:160]); print("   i8  :", q[:160])
