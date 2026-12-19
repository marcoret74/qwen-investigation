import json, subprocess, sys, time, select
sys.path.insert(0,'/home/marco/source/repos/aquifer/tools')
sys.path.insert(0,'/home/marco/source/repos/qwen-quant-lab/scripts')
from oracle_qwen import Tokenizer
import importlib.util
spec=importlib.util.spec_from_file_location('eval_facts','/home/marco/source/repos/qwen-quant-lab/scripts/eval_facts.py')
ef=importlib.util.module_from_spec(spec); spec.loader.exec_module(ef)
DATA='/home/marco/source/repos/qwen-quant-lab/data/capitales.tsv'
tok=Tokenizer('/home/marco/aq-models/qwen7b_affine/tokenizer.json')
BIN='/home/marco/source/repos/aquifer/build/generate_aquifer'
ART='/home/marco/aq-models/qwen7b_affine'
puntos=ef.leer_hechos(DATA)
p=subprocess.Popen([BIN,ART,'--interactive','--ctx','256','--threads','4','--eos','151643,151645','--mem-policy','auto','--prefill-batch','16','--spec','0','--n','8'],stdin=subprocess.PIPE,stdout=subprocess.PIPE,stderr=subprocess.DEVNULL,text=True,bufsize=1)
while True:
    l=p.stdout.readline()
    if not l: raise RuntimeError('no ready')
    if l.strip()=='READY': break
def fmt(q):
    return f"<|im_start|>system\nYou are a helpful assistant.<|im_end|>\n<|im_start|>user\n{q}<|im_end|>\n<|im_start|>assistant\n"
rows=[]; est=0; ali=0; t_all=time.perf_counter()
for pais,capital in puntos:
    q=f"¿Cuál es la capital de {pais}? Responde solo con el nombre de la ciudad."
    ids=tok.encode(fmt(q),allow_special=False)
    t0=time.perf_counter()
    p.stdin.write('PROMPT '+','.join(map(str,ids))+'\n'); p.stdin.flush()
    toks=[]; first=None
    while True:
        l=p.stdout.readline().strip()
        if l=='DONE': break
        if l.startswith('TOKEN '):
            if first is None: first=time.perf_counter()-t0
            toks.append(int(l.split()[1]))
    dt=time.perf_counter()-t0
    toks=[t for t in toks if t not in (151643,151645)]
    resp=tok.decode(toks).replace('<|im_end|>','').strip()
    e,a=ef.acierta(capital,resp)
    est+=e; ali+=a
    rows.append({'pais':pais,'esperado':capital,'respuesta':resp,'estricto':e,'alias':a,'lat_ms':dt*1000})
    print(f"{len(rows):2d}/{len(puntos)} {pais:15s} -> {resp[:35]:35s} {'OK' if e else ('alias' if a else 'X')} {dt*1000:.0f}ms",flush=True)
p.stdin.write('QUIT\n'); p.stdin.flush()
try: p.wait(timeout=5)
except: p.kill()
tot=time.perf_counter()-t_all
print(f"RESULT qwen7b affine: estricta {est}/50 alias {ali}/50 total {tot:.1f}s p50 {sorted(r['lat_ms'] for r in rows)[25]:.0f}ms",flush=True)
json.dump({'name':'qwen7b_affine_7B','strict':est,'alias':ali,'n':len(puntos),'total_s':tot,'rows':rows},open('/tmp/opencode/facts_qwen7b_affine.json','w'),indent=1,ensure_ascii=False)
