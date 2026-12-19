import json, math, sys, time
import numpy as np, torch, torch.nn.functional as F
sys.path.insert(0,'/home/marco/source/repos/aquifer/tools')
from oracle_qwen import Qwen, Tokenizer
import importlib.util
spec=importlib.util.spec_from_file_location('pa','/home/marco/source/repos/aquifer/tools/ppl_artifact.py')
pa=importlib.util.module_from_spec(spec); spec.loader.exec_module(pa)
MODEL='/tmp/opencode/oracle_qwen05'; ART='/home/marco/aq-models/qwen05_affine'
cfg=json.load(open(MODEL+'/config.json')); tok=Tokenizer(MODEL+'/tokenizer.json')
art=pa.Artefacto(ART); m=Qwen(MODEL,cfg); m.lowmem=True; m.quant=False
m.w=lambda name: art.get('model.'+name)
m.wb=lambda name: (art.get('model.'+name) if art.tiene('model.'+name) else None)
def forward(ids, fac=None, collect=None, need_logits=True):
    T=len(ids); x=m.w('embed_tokens.weight')[torch.tensor(ids)]
    for L in range(m.nL):
        p=f'layers.{L}.'
        h=m.rmsnorm(x,m.wq(p+'input_layernorm.weight'))
        q=F.linear(h,m.wq(p+'self_attn.q_proj.weight'),m.wb(p+'self_attn.q_proj.bias'))
        k=F.linear(h,m.wq(p+'self_attn.k_proj.weight'),m.wb(p+'self_attn.k_proj.bias'))
        v=F.linear(h,m.wq(p+'self_attn.v_proj.weight'),m.wb(p+'self_attn.v_proj.bias'))
        q,k=m.rope(q,k,0); rep=m.nH//m.nKV
        kk=k.view(T,m.nKV,m.d).repeat_interleave(rep,dim=1); vv=v.view(T,m.nKV,m.d).repeat_interleave(rep,dim=1)
        qq=q.view(T,m.nH,m.d).transpose(0,1); kk=kk.transpose(0,1); vv=vv.transpose(0,1)
        att=(qq@kk.transpose(-1,-2))/math.sqrt(m.d)
        att=att.masked_fill(torch.triu(torch.ones(T,T,dtype=torch.bool),diagonal=1),float('-inf'))
        att=torch.softmax(att,dim=-1)
        o=(att@vv).transpose(0,1).reshape(T,m.H)
        x=x+F.linear(o,m.wq(p+'self_attn.o_proj.weight'))
        h=m.rmsnorm(x,m.wq(p+'post_attention_layernorm.weight'))
        if collect is not None:
            for key in ('gate_proj.weight','up_proj.weight'):
                ss=h.pow(2).sum(0).double(); collect[(L,key)]=collect.get((L,key),0)+ss
        def apply(key, inp):
            f=fac.get((L,key)) if fac is not None else None
            if f is None: return F.linear(inp,m.wq(p+'mlp.'+key))
            idxS,idxR,Ws,B,A=f
            ys=F.linear(inp[:,idxS],Ws)
            if B is not None: ys=ys+torch.matmul(torch.matmul(inp[:,idxR],B),A)
            return ys
        gate=apply('gate_proj.weight',h); up=apply('up_proj.weight',h); act=F.silu(gate)*up
        if collect is not None:
            ss=act.pow(2).sum(0).double(); collect[(L,'down_proj.weight')]=collect.get((L,'down_proj.weight'),0)+ss
        x=x+apply('down_proj.weight',act)
    if not need_logits: return None
    xn=m.rmsnorm(x,m.w('norm.weight')); return F.linear(xn,m.wq('embed_tokens.weight'))
cal_ids=tok.encode(open('/tmp/opencode/qwenembed_tmp/corpus_es.txt',encoding='utf-8').read(),allow_special=False)[:256]
acc={}
with torch.no_grad(): forward(cal_ids,None,collect=acc,need_logits=False)
Ntok=len(cal_ids); rms={k:torch.sqrt(v/Ntok).float() for k,v in acc.items()}
def factor_layer(L,sfrac,r):
    fac={}
    p=f'layers.{L}.mlp.'
    for key in ('gate_proj.weight','up_proj.weight','down_proj.weight'):
        W=m.wq(p+key); s=rms[(L,key)]; K=W.shape[1]; S=max(1,int(K*sfrac))
        order=torch.argsort(s,descending=True); idxS=order[:S].sort().values; idxR=order[S:].sort().values
        Ws=W[:,idxS].contiguous(); Wr=W[:,idxR].contiguous()
        if idxR.numel()==0: fac[(L,key)]=(idxS,idxR,Ws,None,None); continue
        sr=s[idxR]; We=Wr*sr[None,:]; rr=min(r,K-S)
        if W.shape[0]>=We.shape[1]:
            G=We.T@We; ev,V=torch.linalg.eigh(G); Vr=V[:,-rr:]
            A=(We@Vr).T.contiguous(); B=(Vr/sr[:,None]).contiguous()
        else:
            G=We@We.T; ev,U=torch.linalg.eigh(G); Ur=U[:,-rr:]
            B=((We.T@Ur)/sr[:,None]).contiguous(); A=Ur.T.contiguous()
        fac[(L,key)]=(idxS,idxR,Ws,B,A)
    return fac
def ppl(ids,fac=None):
    with torch.no_grad(): lg=forward(ids,fac)
    lp=torch.log_softmax(lg.float(),-1); start=len(ids)//2
    nll=[-lp[t,ids[t+1]].item() for t in range(start,len(ids)-1)]
    return math.exp(sum(nll)/max(1,len(nll)))
ids=tok.encode(open('/tmp/opencode/qwenembed_tmp/corpus_es.txt',encoding='utf-8').read(),allow_special=False)[:512]
base=ppl(ids); print(f'baseline {base:.4f}',flush=True)
sfrac=0.5; r=192
order=[20,12,16,14,1,13,7,19,6,8,11,10,21,2,15,22,18,17,4,3,9,5]  # excluye 0 y 23
for nsel in [4,8,12]:
    fac={}
    for L in order[:nsel]:
        fac.update(factor_layer(L,sfrac,r))
    p=ppl(ids,fac)
    tot_ratio=1.0 - (nsel/24.0)*(1.0-0.7049)*(313.8/493.8)
    print(f'comprimir {nsel:2d} capas (S50 r192): PPL={p:.4f} d={100*(p/base-1):+6.1f}% bytes_modelo~{100*tot_ratio:.1f}%',flush=True)
