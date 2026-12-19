import subprocess,sys,time,json
sys.path.insert(0,'/home/marco/source/repos/aquifer/tools')
sys.path.insert(0,'/home/marco/source/repos/qwen-quant-lab/scripts')
from oracle_qwen import Tokenizer
import importlib.util
spec=importlib.util.spec_from_file_location('ef','/home/marco/source/repos/qwen-quant-lab/scripts/eval_facts.py')
ef=importlib.util.module_from_spec(spec); spec.loader.exec_module(ef)
puntos=ef.leer_hechos('/home/marco/source/repos/qwen-quant-lab/data/capitales.tsv')
BIN='/home/marco/source/repos/aquifer/build/generate_aquifer'; TOK='/home/marco/aq-models/qwen05/tokenizer.json'
def fmt(q): return f"<|im_start|>system\nYou are a helpful assistant.<|im_end|>\n<|im_start|>user\n{q}<|im_end|>\n<|im_start|>assistant\n"
def run(art,tok,n=8):
    p=subprocess.Popen([BIN,art,'--interactive','--ctx','256','--threads','4','--eos','151643,151645','--mem-policy','auto','--prefill-batch','16','--spec','0','--n',str(n)],stdin=subprocess.PIPE,stdout=subprocess.PIPE,stderr=subprocess.DEVNULL,text=True,bufsize=1)
    while True:
        l=p.stdout.readline()
        if not l: raise RuntimeError('ready')
        if l.strip()=='READY': break
    res=[]; t0=time.perf_counter()
    for pais,cap in puntos:
        ids=tok.encode(fmt(f"¿Cuál es la capital de {pais}? Responde solo con el nombre de la ciudad."),allow_special=False)
        p.stdin.write('PROMPT '+','.join(map(str,ids))+'\n'); p.stdin.flush(); toks=[]
        while True:
            l=p.stdout.readline().strip()
            if l=='DONE': break
            if l.startswith('TOKEN '): toks.append(int(l.split()[1]))
        toks=[t for t in toks if t not in (151643,151645)]
        resp=tok.decode(toks).replace('<|im_end|>','').strip()
        e,a=ef.acierta(cap,resp); res.append((pais,cap,resp,e,a))
    p.stdin.write('QUIT\n'); p.stdin.flush()
    try:p.wait(timeout=5)
    except:p.kill()
    return res,time.perf_counter()-t0
tok=Tokenizer(TOK)
base,tb=run('/home/marco/aq-models/qwen05_affine',tok)
lora,tl=run('/tmp/opencode/aquifer_lora/art_qwen05_lora_mix',tok)
print('BASE estricta',sum(x[3] for x in base),'/50 alias',sum(x[4] for x in base),'/50 ti %.1fs'%tb)
print('LORA estricta',sum(x[3] for x in lora),'/50 alias',sum(x[4] for x in lora),'/50 ti %.1fs'%tl)
for b,l in zip(base,lora):
    if b[3:]!=l[3:]: print(f"  {b[0]:12s} base={b[2][:25]!r}/{b[3]} lora={l[2][:25]!r}/{l[3]}")
# general sanity prompt
def gen(art,prompt,n=24):
    p=subprocess.Popen([BIN,art,'--interactive','--ctx','256','--threads','4','--eos','151643,151645','--mem-policy','auto','--prefill-batch','16','--spec','0','--n',str(n)],stdin=subprocess.PIPE,stdout=subprocess.PIPE,stderr=subprocess.DEVNULL,text=True,bufsize=1)
    while p.stdout.readline().strip()!='READY': pass
    ids=tok.encode(fmt(prompt),allow_special=False)
    p.stdin.write('PROMPT '+','.join(map(str,ids))+'\n'); p.stdin.flush(); toks=[]
    while True:
        l=p.stdout.readline().strip()
        if l=='DONE': break
        if l.startswith('TOKEN '): toks.append(int(l.split()[1]))
    p.stdin.write('QUIT\n'); p.stdin.flush()
    try:p.wait(timeout=5)
    except:p.kill()
    return tok.decode([t for t in toks if t not in (151643,151645)]).replace('<|im_end|>','').strip()
for art,name in [('/home/marco/aq-models/qwen05_affine','BASE'),('/tmp/opencode/aquifer_lora/art_qwen05_lora_mix','LORA')]:
    print(name,'general:',gen(art,'Explica brevemente qué es un puntero en C++.').replace('\n',' ')[:200])
