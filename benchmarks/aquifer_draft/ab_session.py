import subprocess,sys,time,os
sys.path.insert(0,'/home/marco/source/repos/aquifer/tools')
from oracle_qwen import Tokenizer
tok=Tokenizer('/home/marco/aq-models/qwen7b_affine/tokenizer.json')
BIN='/home/marco/source/repos/aquifer/build/generate_aquifer'; T='/home/marco/aq-models/qwen7b_affine'; D='/home/marco/aq-models/qwen05_affine'; PROXY='/home/marco/source/repos/aquifer/tools/draft_proxy.py'
prompt="<|im_start|>system\nEres un asistente técnico útil. Responde en español.<|im_end|>\n<|im_start|>user\n¿Qué es un puntero en C++?<|im_end|>\n<|im_start|>assistant\n"
ids=tok.encode(prompt,allow_special=False); N=32
def start(cmd):
 p=subprocess.Popen(cmd,stdin=subprocess.PIPE,stdout=subprocess.PIPE,stderr=subprocess.DEVNULL,text=True,bufsize=1)
 while True:
  l=p.stdout.readline()
  if not l: raise RuntimeError('dead')
  if l.strip()=='READY': break
 return p
def run(kind):
 if kind=='target':
  p=start([BIN,T,'--interactive','--ctx','1024','--threads','4','--eos','151643,151645','--mem-policy','auto','--prefill-batch','8','--spec','0','--n',str(N)])
  line='PROMPT '+','.join(map(str,ids))+'\n'
 else:
  p=start([sys.executable,PROXY,T,'--draft',D,'--bin',BIN,'--ctx','1024','--threads','4','--eos','151643,151645','--mem-policy','auto','--prefill-batch','8','--n',str(N),'--k','4'])
  line='PROMPT '+','.join(map(str,ids))+'\n'
 t0=time.perf_counter(); p.stdin.write(line); p.stdin.flush(); first=None; out=[]
 for l in p.stdout:
  s=l.strip()
  if s=='DONE': break
  if s.startswith('TOKEN '):
   if first is None: first=time.perf_counter()-t0
   out.append(int(s.split()[1]))
 dt=time.perf_counter()-t0
 try: p.stdin.write('QUIT\n'); p.stdin.flush(); p.wait(timeout=3)
 except: p.kill()
 return out,first,dt
seq=['target','draft','draft','target','target','draft']
for i,k in enumerate(seq):
 time.sleep(5)
 out,ttft,dt=run(k)
 print(f"{i} {k:6s} ttft={ttft*1000:.0f}ms total={dt:.2f}s {len(out)/dt:.2f} tok/s hash={hash(tuple(out))&0xffffffff:08x} out0={out[:5]}",flush=True)
