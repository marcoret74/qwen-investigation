import argparse, json, math, os, sys, time
import torch, torch.nn as nn, torch.nn.functional as F
sys.path.insert(0,'/home/marco/source/repos/aquifer/tools')
from oracle_qwen import Tokenizer
import importlib.util
spec=importlib.util.spec_from_file_location('pa','/home/marco/source/repos/aquifer/tools/ppl_artifact.py')
pa=importlib.util.module_from_spec(spec); spec.loader.exec_module(pa)
torch.set_num_threads(4)
MODEL='/tmp/opencode/oracle_qwen05'; ART='/home/marco/aq-models/qwen05_affine'
cfg=json.load(open(MODEL+'/config.json')); tok=Tokenizer(MODEL+'/tokenizer.json')
H=cfg['hidden_size']; nL=cfg['num_hidden_layers']; nH=cfg['num_attention_heads']; nKV=cfg['num_key_value_heads']; d=H//nH; eps=cfg['rms_norm_eps']; theta=cfg['rope_theta']
inv_freq=1.0/(theta**(torch.arange(0,d,2,dtype=torch.float32)/d))

print('cargando artefacto 0.5B a float32...',flush=True)
t0=time.time(); art=pa.Artefacto(ART)
def W(name): return art.get('model.'+name).float().contiguous()
weights={}
weights['embed_tokens.weight']=W('embed_tokens.weight')
for L in range(nL):
    p=f'layers.{L}.'
    weights[p+'input_layernorm.weight']=W(p+'input_layernorm.weight')
    for k in ('q_proj.weight','q_proj.bias','k_proj.weight','k_proj.bias','v_proj.weight','v_proj.bias','o_proj.weight'):
        weights[p+'self_attn.'+k]=W(p+'self_attn.'+k)
    weights[p+'post_attention_layernorm.weight']=W(p+'post_attention_layernorm.weight')
    for k in ('gate_proj.weight','up_proj.weight','down_proj.weight'):
        weights[p+'mlp.'+k]=W(p+'mlp.'+k)
weights['norm.weight']=W('norm.weight')
for v in weights.values(): v.requires_grad_(False)
print('pesos cargados en %.1fs  tensores=%d'%(time.time()-t0,len(weights)),flush=True)

def rmsnorm(x, w):
    return x * torch.rsqrt(x.pow(2).mean(-1,keepdim=True)+eps) * w

def rope(q,k):
    T=q.shape[0]
    freqs=torch.outer(torch.arange(T,dtype=torch.float32),inv_freq)
    emb=torch.cat([freqs,freqs],-1); cos,sin=emb.cos(),emb.sin()
    def rot(x):
        return x*cos[:,None,:]+torch.cat([-x[...,d//2:],x[...,:d//2]],-1)*sin[:,None,:]
    return rot(q.view(T,nH,d)), rot(k.view(T,nKV,d))

rank=2
class LoRA(nn.Module):
    def __init__(self,N,K):
        super().__init__()
        self.A=nn.Parameter(torch.randn(rank,K)*0.01)
        self.B=nn.Parameter(torch.zeros(N,rank))
    def delta(self,x):
        return (x @ self.A.t()) @ self.B.t() * (1.0/rank)

loras={}
for L in range(nL):
    p=f'layers.{L}.mlp.'
    for k in ('gate_proj.weight','up_proj.weight','down_proj.weight'):
        name=p+k; N,K=weights[name].shape; loras[name]=LoRA(N,K)
params=[p for m in loras.values() for p in m.parameters()]
print('LoRA params:',sum(p.numel() for p in params),'rank',rank,flush=True)

def lin(x,name):
    y=F.linear(x,weights[name])
    m=loras.get(name)
    if m is not None: y=y+m.delta(x)
    return y

def forward(ids):
    T=len(ids); x=weights['embed_tokens.weight'][torch.tensor(ids)]
    for L in range(nL):
        p=f'layers.{L}.'
        h=rmsnorm(x,weights[p+'input_layernorm.weight'])
        q=lin(h,p+'self_attn.q_proj.weight')+weights[p+'self_attn.q_proj.bias']
        k=lin(h,p+'self_attn.k_proj.weight')+weights[p+'self_attn.k_proj.bias']
        v=lin(h,p+'self_attn.v_proj.weight')+weights[p+'self_attn.v_proj.bias']
        q,k=rope(q,k)
        rep=nH//nKV
        kk=k.repeat_interleave(rep,dim=1); vv=v.view(T,nKV,d).repeat_interleave(rep,dim=1)
        att=(q.transpose(0,1)@kk.transpose(0,1).transpose(-1,-2))/math.sqrt(d)
        att=att.masked_fill(torch.triu(torch.ones(T,T,dtype=torch.bool),diagonal=1),float('-inf'))
        att=torch.softmax(att,-1)
        o=(att@vv.transpose(0,1)).transpose(0,1).reshape(T,H)
        x=x+lin(o,p+'self_attn.o_proj.weight')
        h=rmsnorm(x,weights[p+'post_attention_layernorm.weight'])
        g=lin(h,p+'mlp.gate_proj.weight'); u=lin(h,p+'mlp.up_proj.weight')
        x=x+lin(F.silu(g)*u,p+'mlp.down_proj.weight')
    return F.linear(rmsnorm(x,weights['norm.weight']),weights['embed_tokens.weight'])

def fmt(q):
    return f"<|im_start|>system\nYou are a helpful assistant.<|im_end|>\n<|im_start|>user\n{q}<|im_end|>\n<|im_start|>assistant\n"
D=json.load(open('/home/marco/source/repos/qwen-investigation/benchmarks/aquifer_distill/facts_qwen7b_affine.json'))
samples=[]
for r in D['rows']:
    ans=r['respuesta'].split('<|im_end')[0].strip()
    if not ans: continue
    q=f"¿Cuál es la capital de {r['pais']}? Responde solo con el nombre de la ciudad."
    pre=tok.encode(fmt(q),allow_special=False)
    full=tok.encode(fmt(q)+ans+'<|im_end|>\n',allow_special=False)
    samples.append((pre,full))
print('muestras:',len(samples),flush=True)
ap=argparse.ArgumentParser(); ap.add_argument('--samples',type=int,default=50); ap.add_argument('--epochs',type=int,default=1)
a=ap.parse_args(); train_samples=samples[:a.samples]; heldout=samples[a.samples:]
opt=torch.optim.AdamW(params,lr=2e-4,weight_decay=0.0)
def loss_of(sample):
    pre,ids=sample; T=len(ids); start=len(pre)
    logits=forward(ids)
    if start>=T: return torch.tensor(0.0)
    lg=logits[start-1:T-1]; tgt=torch.tensor(ids[start:T])
    return F.cross_entropy(lg,tgt)
# texto general para regularizar (replay)
txt_ids=tok.encode(open('/tmp/opencode/qwenembed_tmp/corpus_es.txt',encoding='utf-8').read(),allow_special=False)
train_text=[txt_ids[i:i+48] for i in range(0,min(1600,len(txt_ids)-48),48)][:32]
held_text=[txt_ids[2000+i:2000+i+64] for i in range(0,min(256,len(txt_ids)-2064),64)]
def text_loss(ids):
    with torch.no_grad(): logits=forward(ids)
    return F.cross_entropy(logits[:-1],torch.tensor(ids[1:])).item()
def eval_loss():
    if not heldout: return float('nan')
    with torch.no_grad():
        ls=[loss_of(s).item() for s in heldout]
    return sum(ls)/len(ls)
print('holdout inicial QA loss=%.4f  gen_text=%.4f'%(eval_loss(),sum(text_loss(x) for x in held_text)/max(1,len(held_text))),flush=True)
t0=time.time()
for ep in range(a.epochs):
    ts=time.time(); qa_sum=0.0; tx_sum=0.0
    steps=[]
    for s in train_samples: steps.append(('qa',s))
    for x in train_text: steps.append(('tx',x))
    # intercalar: 2 QA por cada texto aprox
    import random; rng=random.Random(ep)
    steps.sort(key=lambda z: rng.random())
    for i,(kind,data) in enumerate(steps):
        opt.zero_grad()
        if kind=='qa': loss=loss_of(data); qa_sum+=loss.item()
        else:
            logits=forward(data); loss=F.cross_entropy(logits[:-1],torch.tensor(data[1:])); tx_sum+=loss.item()
        loss.backward(); torch.nn.utils.clip_grad_norm_(params,1.0); opt.step()
        if (i+1)%20==0:
            print(f'ep{ep+1} {i+1}/{len(steps)} {kind} loss={loss.item():.4f} elapsed={time.time()-ts:.1f}s',flush=True)
    print(f'EPOCH {ep+1}: QA_loss={qa_sum/len(train_samples):.4f} TX_loss={tx_sum/len(train_text):.4f} tiempo {time.time()-ts:.1f}s',flush=True)
print('TOTAL %.1fs holdout QA loss=%.4f gen_text=%.4f'%(time.time()-t0,eval_loss(),sum(text_loss(x) for x in held_text)/max(1,len(held_text))),flush=True)
torch.save({k:{'A':m.A.detach(),'B':m.B.detach()} for k,m in loras.items()},'/tmp/opencode/aquifer_lora/lora_qwen05_mix.pt')
print('guardado adapter',flush=True)
