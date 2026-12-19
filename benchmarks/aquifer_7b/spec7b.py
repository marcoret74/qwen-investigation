import subprocess, sys, time, os, re
sys.path.insert(0,'/home/marco/source/repos/aquifer/tools')
from oracle_qwen import Tokenizer
BIN='/home/marco/source/repos/aquifer/build/generate_aquifer'
ART='/home/marco/aq-models/qwen7b_affine'
TOK='/home/marco/aq-models/qwen7b_affine/tokenizer.json'
tok=Tokenizer(TOK)
prompts=[
 ("repeat", "Repite exactamente esta lista: manzana, pera, uva, manzana, pera, uva, manzana, pera, uva, manzana, pera, uva, manzana, pera, uva, manzana, pera, uva.\nRespuesta: manzana, pera, uva, manzana, pera, uva, manzana, pera, uva, manzana, pera, uva, "),
 ("natural", "¿Cuál es la capital de Francia? Explica en una oración."),
 ("code", "def fibonacci(n):\n    if n <= 1:\n        return n\n    return fibonacci(n-1) + fibonacci(n-2)\n\n# Ejemplo de uso:\nfor i in range(10):\n    print(fibonacci(i))\n\n# Ahora otra vez igual:\ndef fibonacci(n):\n    if n <= 1:\n        return n\n    return fibonacci(n-1) + fibonacci(n-2)\n\n# Ejemplo de uso:\nfor i in range(10):\n    print("),
]
ids_list=[(name, tok.encode(t,allow_special=False)) for name,t in prompts]
def run(spec, ids, n=32):
    cmd=[BIN,ART,'--interactive','--threads','4','--n',str(n),'--ctx','1024','--eos','151643,151645','--prefill-batch','8','--mem-policy','auto','--spec',str(spec),'--spec-min','2','--spec-max','8','--temperature','0','--repeat-penalty','1.0']
    p=subprocess.Popen(cmd,stdin=subprocess.PIPE,stdout=subprocess.PIPE,stderr=subprocess.DEVNULL,text=True,bufsize=1)
    # wait READY
    while True:
        l=p.stdout.readline()
        if not l: raise RuntimeError('no READY')
        if l.strip()=='READY': break
    # RESET then PROMPT
    p.stdin.write('RESET\n'); p.stdin.flush()
    out=[]; 
    # measure from PROMPT write to DONE
    t0=time.perf_counter()
    p.stdin.write('PROMPT '+','.join(map(str,ids))+'\n'); p.stdin.flush()
    while True:
        l=p.stdout.readline()
        if not l: raise RuntimeError('EOF')
        s=l.strip()
        if s.startswith('TOKEN '): out.append(int(s.split()[1]))
        elif s=='DONE': break
    dt=time.perf_counter()-t0
    p.stdin.write('STATS\n'); p.stdin.flush()
    st=p.stdout.readline().strip()
    p.stdin.write('QUIT\n'); p.stdin.flush(); p.stdin.close()
    try: p.wait(timeout=5)
    except: p.kill()
    return out, dt, st
for name, ids in ids_list:
    print(f"=== {name} prompt_tokens={len(ids)}", flush=True)
    outs={}
    for spec in [0,4,8]:
        out,dt,st=run(spec,ids,32)
        outs[spec]=out
        print(f"  spec={spec}: wall={dt:.2f}s  tokens={len(out)}  {st}  hash={hash(tuple(out))&0xffffffff:08x}", flush=True)
    print("  tokens_identical(spec0 vs 4 vs 8):", outs[0]==outs[4]==outs[8], "text:", tok.decode(outs[0][:12], strip_leading_space=False).replace('\n',' ')[:100], flush=True)
