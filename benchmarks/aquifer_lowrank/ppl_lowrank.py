import json, math, sys, time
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

print('precomputando subespacios (Gram eig 896x896) por capa...',flush=True)
t0=time.time()
# eigvecs: for gate/up (K=896): V (K,K); down (N=896): U (N,N)
bases={}
for L in range(m.nL):
    p=f'layers.{L}.mlp.'
    for key in ('gate_proj.weight','up_proj.weight'):
        W=m.wq(p+key)  # N x K
        G=W.T@W
        ev,V=torch.linalg.eigh(G)
        bases[(L,key)]=V.contiguous()
    W=m.wq(p+'down_proj.weight') # N x K (N=896)
    G=W@W.T
    ev,U=torch.linalg.eigh(G)
    bases[(L,'down_proj.weight')]=U.contiguous()
print('bases listas en %.1fs'%(time.time()-t0),flush=True)

def build_factors(r):
    fac={}
    for L in range(m.nL):
        p=f'layers.{L}.mlp.'
        for key in ('gate_proj.weight','up_proj.weight'):
            W=m.wq(p+key)  # [N,K]
            Vr=bases[(L,key)][:,-r:]  # K x r
            B=Vr.contiguous()          # K x r
            A=(W@Vr).T.contiguous()    # r x N
            fac[(L,key)]=(B,A)
        W=m.wq(p+'down_proj.weight')  # [N,K], N=896
        Ur=bases[(L,'down_proj.weight')][:,-r:] # N x r
        B=(W.T@Ur).contiguous()        # K x r
        A=Ur.T.contiguous()            # r x N
        fac[(L,'down_proj.weight')]=(B,A)
    return fac

def fwd(ids, fac=None):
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
        if fac is None:
            gate=F.linear(h,m.wq(p+'mlp.gate_proj.weight'))
            up=F.linear(h,m.wq(p+'mlp.up_proj.weight'))
            act=F.silu(gate)*up
            x=x+F.linear(act,m.wq(p+'mlp.down_proj.weight'))
        else:
            Bg,Ag=fac[(L,'gate_proj.weight')]; Bu,Au=fac[(L,'up_proj.weight')]; Bd,Ad=fac[(L,'down_proj.weight')]
            gate=torch.matmul(torch.matmul(h,Bg),Ag)
            up=torch.matmul(torch.matmul(h,Bu),Au)
            act=F.silu(gate)*up
            x=x+torch.matmul(torch.matmul(act,Bd),Ad)
    xn=m.rmsnorm(x,m.w('norm.weight'))
    return F.linear(xn,m.wq('embed_tokens.weight'))

def ppl_for(ids, fac=None):
    with torch.no_grad(): lg=fwd(ids,fac)
    lp=torch.log_softmax(lg.float(),-1)
    start=len(ids)//2
    nll=[-lp[t,ids[t+1]].item() for t in range(start,len(ids)-1)]
    return math.exp(sum(nll)/max(1,len(nll)))

ids=tok.encode(open('/tmp/opencode/qwenembed_tmp/corpus_es.txt',encoding='utf-8').read(),allow_special=False)[:512]
print('tokens',len(ids),flush=True)
t0=time.time(); base=ppl_for(ids); print(f'baseline: PPL={base:.4f} ({time.time()-t0:.1f}s)',flush=True)
# full params MLP per layer: 3*4864*896; factor ratio r*(1/4864+1/896)
for r in [768,640,512,384,256]:
    t0=time.time(); fac=build_factors(r); tb=time.time()-t0
    t0=time.time(); p=ppl_for(ids,fac); tf=time.time()-t0
    ratio=r*(1.0/4864+1.0/896)
    print(f'r={r:3d} ({ratio*100:4.1f}% bytes MLP): PPL={p:.4f}  d={100*(p/base-1):+.1f}%  (build {tb:.1f}s fwd {tf:.1f}s)',flush=True)
    del fac
