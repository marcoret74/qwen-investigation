import subprocess, sys, time, select
sys.path.insert(0,'/home/marco/source/repos/aquifer/tools')
from oracle_qwen import Tokenizer
BIN='/tmp/opencode/aquifer_draft/generate_aquifer_draft'
TARGET='/home/marco/aq-models/qwen7b_affine'; DRAFT='/home/marco/aq-models/qwen05_affine'
tok=Tokenizer('/home/marco/aq-models/qwen7b_affine/tokenizer.json')
def start(art):
    p=subprocess.Popen([BIN,art,'--interactive','--n','256','--ctx','512','--eos','151643,151645','--threads','4','--mem-policy','auto','--prefill-batch','8','--spec','0'],stdin=subprocess.PIPE,stdout=subprocess.PIPE,stderr=subprocess.DEVNULL,text=True,bufsize=1)
    while True:
        l=p.stdout.readline()
        if not l: raise RuntimeError('no READY')
        if l.strip()=='READY': break
    return p
def cmd(p,line,timeout=180):
    p.stdin.write(line+'\n'); p.stdin.flush()
    r,_,_=select.select([p.stdout],[],[],timeout)
    if not r: raise RuntimeError('timeout '+line)
    return p.stdout.readline().strip()
def body(tgt,ids,n): cmd(tgt,'BEGIN '+','.join(map(str,ids)))
def target_only(tgt,ids,n,eos={151643,151645}):
    body(tgt,ids,n); out=[]; t0=time.perf_counter()
    for _ in range(n):
        y=int(cmd(tgt,'NEXT').split()[1]); out.append(y)
        if y in eos: break
        cmd(tgt,'COMMIT %d'%y)
    return out,time.perf_counter()-t0
def spec(tgt,drf,ids,n,k,eos={151643,151645}):
    body(tgt,ids,n); body(drf,ids,n); out=[]; prop=acc=rounds=0; t0=time.perf_counter()
    while len(out)<n:
        y=int(cmd(tgt,'NEXT').split()[1])
        dr=cmd(drf,'DRAFT %d'%k).split()
        p=[int(x) for x in dr[1].split(',')] if len(dr)>1 and dr[1] else []
        if not p:
            out.append(y); cmd(tgt,'COMMIT %d'%y); cmd(drf,'COMMIT %d'%y)
        else:
            a=int(cmd(tgt,'VERIFY '+','.join(map(str,p))).split()[1]); prop+=len(p); acc+=a; rounds+=1
            if a==0:
                out.append(y); cmd(drf,'SYNC 0'); cmd(tgt,'COMMIT %d'%y); cmd(drf,'COMMIT %d'%y)
            else:
                out.extend(p[:a]); cmd(drf,'SYNC %d'%a)
            if any(t in eos for t in out): break
    return out,time.perf_counter()-t0,prop,acc,rounds
prompts=[
 ('teorema','Explica brevemente cómo funciona el teorema de Pitágoras y da un ejemplo.',32),
 ('codigo','def fibonacci(n):\n    if n <= 1:\n        return n\n    return fibonacci(n-1) + fibonacci(n-2)\n\n# Ejemplo de uso:\nfor i in range(10):\n    print(fibonacci(i))\n',32),
]
for name,text,n in prompts:
    ids=tok.encode(text,allow_special=False)
    print('===',name,'prompt_tokens',len(ids),flush=True)
    tgt=start(TARGET); drf=start(DRAFT)
    try:
        out0,dt0=target_only(tgt,ids,n); print(f'  target_only {dt0:.2f}s {len(out0)/dt0:.2f} tok/s',flush=True)
        for k in [2,4,6,8]:
            o,dt,p,a,r=spec(tgt,drf,ids,n,k)
            print(f'  k={k}: {dt:.2f}s {len(o)/dt:.2f} tok/s  acc {a}/{p} ({100*a/p if p else 0:.1f}%) rounds={r} identical={o==out0}',flush=True)
    finally:
        for pr in (tgt,drf):
            try: pr.stdin.write('QUIT\n'); pr.stdin.flush(); pr.wait(timeout=5)
            except: pr.kill()
