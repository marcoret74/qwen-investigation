import subprocess, sys, time, select, argparse
sys.path.insert(0,'/home/marco/source/repos/aquifer/tools')
from oracle_qwen import Tokenizer
BIN='/tmp/opencode/aquifer_draft/generate_aquifer_draft'
TARGET='/home/marco/aq-models/qwen7b_affine'
DRAFT='/home/marco/aq-models/qwen05_affine'
TOK='/home/marco/aq-models/qwen7b_affine/tokenizer.json'
tok=Tokenizer(TOK)

def start(art, threads=4, policy='auto'):
    p=subprocess.Popen([BIN,art,'--interactive','--n','256','--ctx','512','--eos','151643,151645','--threads',str(threads),'--mem-policy',policy,'--prefill-batch','8','--spec','0'],stdin=subprocess.PIPE,stdout=subprocess.PIPE,stderr=subprocess.DEVNULL,text=True,bufsize=1)
    while True:
        l=p.stdout.readline()
        if not l: raise RuntimeError('no READY')
        if l.strip()=='READY': break
    return p

def cmd(p,line,timeout=120):
    p.stdin.write(line+'\n'); p.stdin.flush()
    r,_,_=select.select([p.stdout],[],[],timeout)
    if not r: raise RuntimeError('timeout '+line)
    return p.stdout.readline().strip()

def run_spec(tgt,drf,ids,n,k,eos={151643,151645}):
    cmd(tgt,'BEGIN '+','.join(map(str,ids))); cmd(drf,'BEGIN '+','.join(map(str,ids)))
    out=[]; proposed=accepted=rounds=0; t0=time.perf_counter()
    while len(out)<n:
        nx=cmd(tgt,'NEXT'); y=int(nx.split()[1])
        dr=cmd(drf,'DRAFT %d'%k).split()
        prop=[int(x) for x in dr[1].split(',')] if len(dr)>1 and dr[1] else []
        if not prop:
            out.append(y); cmd(tgt,'COMMIT %d'%y); cmd(drf,'COMMIT %d'%y)
        else:
            a=int(cmd(tgt,'VERIFY '+','.join(map(str,prop))).split()[1])
            proposed+=len(prop); accepted+=a; rounds+=1
            if a==0:
                out.append(y); cmd(drf,'SYNC 0'); cmd(tgt,'COMMIT %d'%y); cmd(drf,'COMMIT %d'%y)
            else:
                out.extend(prop[:a]); cmd(drf,'SYNC %d'%a)
            if any(t in eos for t in out): break
    dt=time.perf_counter()-t0
    return out,dt,proposed,accepted,rounds

def run_target_only(tgt,ids,n,eos={151643,151645}):
    cmd(tgt,'BEGIN '+','.join(map(str,ids)))
    out=[]; t0=time.perf_counter()
    for _ in range(n):
        y=int(cmd(tgt,'NEXT').split()[1])
        out.append(y)
        if y in eos: break
        cmd(tgt,'COMMIT %d'%y)
    dt=time.perf_counter()-t0
    return out,dt

prompts=[
 ('natural','¿Cuál es la capital de Francia? Explica en una oración.',16),
 ('codigo','def fibonacci(n):\n    if n <= 1:\n        return n\n    return fibonacci(n-1) + fibonacci(n-2)\n\n# Ejemplo de uso:\nfor i in range(10):\n    print(fibonacci(i))\n',24),
]
for name,text,n in prompts:
    ids=tok.encode(text,allow_special=False)
    print('===',name,'prompt_tokens',len(ids),flush=True)
    # warmup / target baseline
    tgt=start(TARGET); drf=start(DRAFT)
    try:
        out0,dt0=run_target_only(tgt,ids,n)
        out1,dt1,prop,acc,rounds=run_spec(tgt,drf,ids,n,4)
        print(f'  target_only: {dt0:.2f}s ({len(out0)/dt0:.2f} tok/s) tokens={out0[:8]}...',flush=True)
        print(f'  spec k=4   : {dt1:.2f}s ({len(out1)/dt1:.2f} tok/s) accepted {acc}/{prop} ({100*acc/prop if prop else 0:.1f}%) rounds={rounds}',flush=True)
        print(f'  lossless (target_only == spec): {out0==out1}',flush=True)
        if out0!=out1:
            print('  out0',out0); print('  out1',out1)
    finally:
        for p in (tgt,drf):
            try: p.stdin.write('QUIT\n'); p.stdin.flush(); p.wait(timeout=5)
            except: p.kill()
