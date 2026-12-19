import json, math, os, struct, sys, time
import numpy as np, torch, torch.nn.functional as F
sys.path.insert(0,'/home/marco/source/repos/aquifer/tools')
from oracle_qwen import Qwen, Tokenizer
import importlib.util
spec=importlib.util.spec_from_file_location('pa','/home/marco/source/repos/aquifer/tools/ppl_artifact.py')
pa=importlib.util.module_from_spec(spec); spec.loader.exec_module(pa)
MODEL='/tmp/opencode/oracle_qwen05'; ART='/home/marco/aq-models/qwen05_affine'
cfg=json.load(open(MODEL+'/config.json')); tok=Tokenizer(MODEL+'/tokenizer.json')
art=pa.Artefacto(ART)
m=Qwen(MODEL,cfg); m.lowmem=True; m.quant=False
m.w=lambda name: art.get('model.'+name)
m.wb=lambda name: (art.get('model.'+name) if art.tiene('model.'+name) else None)
# load diamond crystal
raw=open(ART+'/diamond.bin','rb').read()
magic=raw[:8]; NLY,H,INTER=struct.unpack('<III',raw[8:20]); off=20
crystal=[]
for L in range(NLY):
    v3=np.frombuffer(raw,dtype=np.float32,count=3*H,offset=off).copy().reshape(3,H); off+=3*H*4
    wm=np.frombuffer(raw,dtype=np.float32,count=H,offset=off).copy(); off+=H*4
    p3=np.frombuffer(raw,dtype=np.float32,count=INTER*3,offset=off).copy().reshape(INTER,3); off+=INTER*3*4
    crystal.append((torch.from_numpy(v3),torch.from_numpy(wm),torch.from_numpy(p3)))
assert off==len(raw), (off,len(raw))
print('crystal',NLY,H,INTER,'bytes ok',flush=True)

def fwd(ids, ratio, static_mask=None):
    T=len(ids)
    x=m.w('embed_tokens.weight')[torch.tensor(ids)]
    for L in range(m.nL):
        p=f'layers.{L}.'
        h=m.rmsnorm(x,m.wq(p+'input_layernorm.weight'))
        q=F.linear(h,m.wq(p+'self_attn.q_proj.weight'),m.wb(p+'self_attn.q_proj.bias'))
        k=F.linear(h,m.wq(p+'self_attn.k_proj.weight'),m.wb(p+'self_attn.k_proj.bias'))
        v=F.linear(h,m.wq(p+'self_attn.v_proj.weight'),m.wb(p+'self_attn.v_proj.bias'))
        q,k=m.rope(q,k,0)
        rep=m.nH//m.nKV
        kk=k.view(T,m.nKV,m.d).repeat_interleave(rep,dim=1)
        vv=v.view(T,m.nKV,m.d).repeat_interleave(rep,dim=1)
        qq=q.view(T,m.nH,m.d).transpose(0,1)
        kk=kk.transpose(0,1); vv=vv.transpose(0,1)
        att=(qq@kk.transpose(-1,-2))/math.sqrt(m.d)
        mask=torch.triu(torch.ones(T,T,dtype=torch.bool),diagonal=1)
        att=att.masked_fill(mask,float('-inf'))
        att=torch.softmax(att,dim=-1)
        o=(att@vv).transpose(0,1).reshape(T,m.H)
        x=x+F.linear(o,m.wq(p+'self_attn.o_proj.weight'))
        h=m.rmsnorm(x,m.wq(p+'post_attention_layernorm.weight'))
        act=F.silu(F.linear(h,m.wq(p+'mlp.gate_proj.weight')))*F.linear(h,m.wq(p+'mlp.up_proj.weight'))
        if ratio<1.0:
            kact=max(1,int(INTER*ratio))
            if static_mask is not None:
                act=act*static_mask[L]
            else:
                v3,wm,p3=crystal[L]
                r=(h-wm)@v3.T
                r=r/(r.norm(dim=-1,keepdim=True)+1e-9)
                sc=r@p3.T  # [T, INTER]
                idx=torch.topk(sc,k=kact,dim=-1).indices
                msk=torch.zeros_like(act)
                msk.scatter_(1,idx,1.0)
                act=act*msk
        x=x+F.linear(act,m.wq(p+'mlp.down_proj.weight'))
    xn=m.rmsnorm(x,m.w('norm.weight'))
    return F.linear(xn,m.wq('embed_tokens.weight'))

def ppl_for(ids, ratio, static_mask=None):
    with torch.no_grad(): lg=fwd(ids,ratio,static_mask)
    lp=torch.log_softmax(lg.float(),-1)
    start=len(ids)//2
    nll=[-lp[t,ids[t+1]].item() for t in range(start,len(ids)-1)]
    return math.exp(sum(nll)/len(nll))

corpus=sys.argv[1] if len(sys.argv)>1 else '/tmp/opencode/qwenembed_tmp/corpus_es.txt'
ids=tok.encode(open(corpus,encoding='utf-8').read(),allow_special=False)[:512]
print('tokens',len(ids),flush=True)
for ratio in [1.0,0.9,0.75,0.5]:
    t0=time.time(); p=ppl_for(ids,ratio); print(f'fovea dynamic ratio={ratio:.2f}: PPL={p:.4f} ({time.time()-t0:.1f}s)',flush=True)
    torch.cuda.empty_cache() if False else None
