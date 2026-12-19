import json, subprocess, sys, time
sys.path.insert(0,'/home/marco/source/repos/aquifer/tools')
sys.path.insert(0,'/home/marco/source/repos/qwen-quant-lab/scripts')
from oracle_qwen import Tokenizer
import importlib.util
spec=importlib.util.spec_from_file_location('eval_facts','/home/marco/source/repos/qwen-quant-lab/scripts/eval_facts.py')
ef=importlib.util.module_from_spec(spec); spec.loader.exec_module(ef)
puntos=ef.leer_hechos('/home/marco/source/repos/qwen-quant-lab/data/capitales.tsv')
BIN='/home/marco/source/repos/aquifer/build/generate_aquifer'
def run(name,art,tokpath,n=8):
    tok=Tokenizer(tokpath)
    p=subprocess.Popen([BIN,art,'--interactive','--ctx','256','--threads','4','--eos','151643,151645','--mem-policy','auto','--prefill-batch','16','--spec','0','--n',str(n)],stdin=subprocess.PIPE,stdout=subprocess.PIPE,stderr=subprocess.DEVNULL,text=True,bufsize=1)
    while True:
        l=p.stdout.readline()
        if not l: raise RuntimeError('ready '+name)
        if l.strip()=='READY': break
    def fmt(q): return f"<|im_start|>system\nYou are a helpful assistant.<|im_end|>\n<|im_start|>user\n{q}<|im_end|>\n<|im_start|>assistant\n"
    est=ali=0; t0=time.perf_counter(); lats=[]
    for pais,cap in puntos:
        ids=tok.encode(fmt(f"¿Cuál es la capital de {pais}? Responde solo con el nombre de la ciudad."),allow_special=False)
        t1=time.perf_counter(); p.stdin.write('PROMPT '+','.join(map(str,ids))+'\n'); p.stdin.flush()
        toks=[]
        while True:
            l=p.stdout.readline().strip()
            if l=='DONE': break
            if l.startswith('TOKEN '): toks.append(int(l.split()[1]))
        lats.append((time.perf_counter()-t1)*1000)
        toks=[t for t in toks if t not in (151643,151645)]
        resp=tok.decode(toks).replace('<|im_end|>','').strip()
        e,a=ef.acierta(cap,resp); est+=e; ali+=a
    tot=time.perf_counter()-t0
    p.stdin.write('QUIT\n'); p.stdin.flush()
    try:p.wait(timeout=5)
    except:p.kill()
    print(f"RESULT {name}: estricta {est}/50 alias {ali}/50 total {tot:.1f}s p50 {sorted(lats)[25]:.0f}ms",flush=True)
for name,art,tokp in [
 ('qwen05_affine','/home/marco/aq-models/qwen05_affine','/home/marco/aq-models/qwen05/tokenizer.json'),
 ('qwen3b_affine','/home/marco/aq-models/qwen3b_affine','/home/marco/aq-models/qwen05/tokenizer.json')]:
    run(name,art,tokp)
