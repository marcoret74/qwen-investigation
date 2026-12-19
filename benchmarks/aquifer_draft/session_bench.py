import subprocess, sys, time, select, os, statistics as st
sys.path.insert(0,'/home/marco/source/repos/aquifer/tools')
from oracle_qwen import Tokenizer
BIN='/home/marco/source/repos/aquifer/build/generate_aquifer'
TARGET='/home/marco/aq-models/qwen7b_affine'; DRAFT='/home/marco/aq-models/qwen05_affine'
PROXY='/home/marco/source/repos/aquifer/tools/draft_proxy.py'
TOK='/home/marco/aq-models/qwen7b_affine/tokenizer.json'
tok=Tokenizer(TOK)
N=32
system="Eres un asistente técnico útil. Responde en español."
users=[
 "¿Qué es un puntero en C++?",
 "Dame un ejemplo breve de un puntero a entero.",
 "¿Qué diferencia hay entre un puntero y una referencia?",
 "Resume la idea anterior en una frase.",
]
def fmt(history):
    out=f"<|im_start|>system\n{system}<|im_end|>\n"
    for role,text in history:
        tag="user" if role=="user" else "assistant"
        out+=f"<|im_start|>{tag}\n{text}<|im_end|>\n"
    out+="<|im_start|>assistant\n"
    return out

def start_target():
    p=subprocess.Popen([BIN,TARGET,'--interactive','--ctx','1024','--threads','4','--eos','151643,151645','--mem-policy','auto','--prefill-batch','8','--spec','0','--n',str(N)],stdin=subprocess.PIPE,stdout=subprocess.PIPE,stderr=subprocess.DEVNULL,text=True,bufsize=1)
    while True:
        l=p.stdout.readline()
        if not l: raise RuntimeError('no ready target')
        if l.strip()=='READY': break
    return p

def start_proxy():
    p=subprocess.Popen([sys.executable,PROXY,TARGET,'--draft',DRAFT,'--bin',BIN,'--ctx','1024','--threads','4','--eos','151643,151645','--mem-policy','auto','--prefill-batch','8','--n',str(N),'--k','4'],stdin=subprocess.PIPE,stdout=subprocess.PIPE,stderr=subprocess.DEVNULL,text=True,bufsize=1)
    while True:
        l=p.stdout.readline()
        if not l: raise RuntimeError('no ready proxy')
        if l.strip()=='READY': break
    return p

def send(proc,line):
    proc.stdin.write(line+'\n'); proc.stdin.flush()

def parse_stats(line):
    f=line.split(); return tuple(int(x) for x in f[1:4]) if len(f)>=4 else (0,0,0)

def run_target_turns(history, all_turns):
    p=start_target(); results=[]; assistant_texts=[]
    try:
        for ui in all_turns:
            hist=history+[('user',ui)]
            ids=tok.encode(fmt(hist),allow_special=False)
            send(p,'PROMPT '+','.join(map(str,ids)))
            t0=time.perf_counter(); first=None; toks=[]
            for line in p.stdout:
                s=line.strip()
                if s=='DONE': break
                if s.startswith('TOKEN '):
                    if first is None: first=time.perf_counter()-t0
                    toks.append(int(s.split()[1]))
            dt=time.perf_counter()-t0
            txt=tok.decode(toks).replace('<|im_end|>','').strip()
            results.append((len(ids),len(toks),first,dt))
            assistant_texts.append(txt)
            history.append(('user',ui)); history.append(('assistant',txt))
    finally:
        try: send(p,'QUIT\n')
        except: pass
        try: p.wait(timeout=3)
        except: p.kill()
    return results, assistant_texts

def run_proxy_turns(system, users, assistant_texts):
    p=start_proxy(); results=[]; history=[]
    try:
        prev_stats=(0,0,0)
        for ui,atxt in zip(users,assistant_texts):
            hist=history+[('user',ui)]
            ids=tok.encode(fmt(hist),allow_special=False)
            send(p,'PROMPT '+','.join(map(str,ids)))
            t0=time.perf_counter(); first=None; toks=[]
            for line in p.stdout:
                s=line.strip()
                if s=='DONE': break
                if s.startswith('TOKEN '):
                    if first is None: first=time.perf_counter()-t0
                    toks.append(int(s.split()[1]))
            dt=time.perf_counter()-t0
            send(p,'STATS')
            st_line=p.stdout.readline().strip()
            cur=parse_stats(st_line)
            delta=tuple(cur[i]-prev_stats[i] for i in range(3)); prev_stats=cur
            results.append((len(ids),len(toks),first,dt,delta))
            history.append(('user',ui)); history.append(('assistant',atxt))
    finally:
        try: send(p,'QUIT\n')
        except: pass
        try: p.wait(timeout=3)
        except: p.kill()
    return results

base_results, asst = run_target_turns([], users)
print("=== TARGET SOLO (7B, sin draft) ===")
for i,(np_,nt,ttft,dt) in enumerate(base_results,1):
    print(f"turno {i}: prompt_tok={np_:3d} gen={nt:2d} ttft={ttft*1000:5.0f}ms total={dt:5.2f}s  {nt/dt:4.2f} tok/s")
print("respuestas:", [a[:45].replace('\n',' ') for a in asst])
print("\n=== DRAFT 0.5B + VERIFY 7B (k=4, proxy, mismo historial) ===")
draft_results=run_proxy_turns(system, users, asst)
for i,(np_,nt,ttft,dt,delta) in enumerate(draft_results,1):
    r,p_,a_=delta
    acc=100*a_/p_ if p_ else 0
    print(f"turno {i}: prompt_tok={np_:3d} gen={nt:2d} ttft={ttft*1000:5.0f}ms total={dt:5.2f}s  {nt/dt:4.2f} tok/s  acc {a_}/{p_} ({acc:.0f}%)")
print("\n=== COMPARATIVA (mismo prompt/historial) ===")
for i,(b,d) in enumerate(zip(base_results,draft_results),1):
    bt=b[3]; dt=d[3]; print(f"turno {i}: target {b[1]/bt:.2f} tok/s -> draft {d[1]/dt:.2f} tok/s  ({dt/bt*100:.0f}% tiempo, {bt/dt:.2f}x)")
