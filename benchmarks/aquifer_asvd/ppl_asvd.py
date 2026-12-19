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

def forward(ids, fac=None, collect=None, need_logits=True):
    T=len(ids); x=m.w('embed_tokens.weight')[torch.tensor(ids)]
    for L in range(m.nL):
        p=f'layers.{L}.'
        h=m.rmsnorm(x,m.wq(p+'input_layernorm.weight'))
        q=F.linear(h,m.wq(p+'self_attn.q_proj.weight'),m.wb(p+'self_attn.q_proj.bias'))
        k=F.linear(h,m.wq(p+'self_attn.k_proj.weight'),m.wb(p+'self_attn.k_proj.bias'))
        v=F.linear(h,m.wq(p+'self_attn.v_proj.weight'),m.wb(p+'self_attn.v_proj.bias'))
        q,k=m.rope(q,k,0)
        rep=m.nH//m.nKV
        kk=k.view(T,m.nKV,m.d).repeat_interleave(rep,dim=1); vv=v.view(T,m.nKV,m.d).repeat_interleave(rep,dim=1)
        qq=q.view(T,m.nH,m.d).transpose(0,1); kk=kk.transpose(0,1); vv=vv.transpose(0,1)
        att=(qq@kk.transpose(-1,-2))/math.sqrt(m.d)
        att=att.masked_fill(torch.triu(torch.ones(T,T,dtype=torch.bool),diagonal=1),float('-inf'))
        att=torch.softmax(att,dim=-1)
        o=(att@vv).transpose(0,1).reshape(T,m.H)
        x=x+F.linear(o,m.wq(p+'self_attn.o_proj.weight'))
        h=m.rmsnorm(x,m.wq(p+'post_attention_layernorm.weight'))
        if collect is not None:
            for key,vec in (('gate_proj.weight',h),('up_proj.weight',h)):
                kk2=(L,key)
                s=collect.get(kk2)
                ss=vec.pow(2).sum(0).double()
                collect[kk2]=ss if s is None else s+ss
        if fac is None:
            gate=F.linear(h,m.wq(p+'mlp.gate_proj.weight')); up=F.linear(h,m.wq(p+'mlp.up_proj.weight'))
            act=F.silu(gate)*up
        else:
            Bg,Ag=fac[(L,'gate_proj.weight')]; Bu,Au=fac[(L,'up_proj.weight')]
            gate=torch.matmul(torch.matmul(h,Bg),Ag); up=torch.matmul(torch.matmul(h,Bu),Au)
            act=F.silu(gate)*up
        if collect is not None:
            kk2=(L,'down_proj.weight'); s=collect.get(kk2)
            ss=act.pow(2).sum(0).double(); collect[kk2]=ss if s is None else s+ss
        if fac is None:
            x=x+F.linear(act,m.wq(p+'mlp.down_proj.weight'))
        else:
            Bd,Ad=fac[(L,'down_proj.weight')]
            x=x+torch.matmul(torch.matmul(act,Bd),Ad)
    if not need_logits: return None
    xn=m.rmsnorm(x,m.w('norm.weight'))
    return F.linear(xn,m.wq('embed_tokens.weight'))

# calibrar activaciones
print('calibrando activaciones...',flush=True)
t0=time.time(); acc={}
cal_ids=tok.encode(open('/tmp/opencode/qwenembed_tmp/corpus_es.txt',encoding='utf-8').read(),allow_special=False)[:256]
with torch.no_grad(): forward(cal_ids, None, collect=acc, need_logits=False)
Ntok=len(cal_ids)
scales={}
for kk,ss in acc.items():
    rms=torch.sqrt(ss/Ntok).float()
    mean=rms.mean()
    sc=(rms/mean).clamp(0.05,20.0)
    scales[kk]=sc
    print(kk,'shapes',sc.numel(),'rms q05/q50/q95:',[round(float(x),3) for x in torch.quantile(rms,torch.tensor([0.05,0.5,0.95]))], 'scale min/max',round(float(sc.min()),2),round(float(sc.max()),2),flush=True)
print('calibrado en %.1fs'%(time.time()-t0),flush=True)

print('precomputando subespacios ponderados...',flush=True)
t0=time.time(); bases={}
for L in range(m.nL):
    p=f'layers.{L}.mlp.'
    for key in ('gate_proj.weight','up_proj.weight'):
        W=m.wq(p+key); s=scales[(L,key)]
        We=W*s[None,:]
        G=We.T@We
        ev,V=torch.linalg.eigh(G)
        bases[(L,key)]=(V.contiguous(),s)
    W=m.wq(p+'down_proj.weight'); s=scales[(L,'down_proj.weight')]
    We=W*s[None,:]
    G=We@We.T
    ev,U=torch.linalg.eigh(G)
    bases[(L,'down_proj.weight')]=(U.contiguous(),s)
print('bases ASVD en %.1fs'%(time.time()-t0),flush=True)

def build(r):
    fac={}
    for L in range(m.nL):
        p=f'layers.{L}.mlp.'
        for key in ('gate_proj.weight','up_proj.weight'):
            W=m.wq(p+key); V,s=bases[(L,key)]
            We=W*s[None,:]
            Vr=V[:,-r:]  # K x r
            A=(We@Vr).T.contiguous()          # r x N
            B=(Vr/s[:,None]).contiguous()     # K x r
            fac[(L,key)]=(B,A)
        W=m.wq(p+'down_proj.weight'); U,s=bases[(L,'down_proj.weight')]
        We=W*s[None,:]
        Ur=U[:,-r:]  # N x r
        B=((We.T@Ur)/s[:,None]).contiguous()  # K x r
        A=Ur.T.contiguous()                    # r x N
        fac[(L,'down_proj.weight')]=(B,A)
    return fac

def ppl(ids,fac=None):
    with torch.no_grad(): lg=forward(ids,fac)
    lp=torch.log_softmax(lg.float(),-1); start=len(ids)//2
    nll=[-lp[t,ids[t+1]].item() for t in range(start,len(ids)-1)]
    return math.exp(sum(nll)/max(1,len(nll)))

ids=tok.encode(open('/tmp/opencode/qwenembed_tmp/corpus_es.txt',encoding='utf-8').read(),allow_special=False)[:512]
t0=time.time(); base=ppl(ids); print(f'baseline: PPL={base:.4f} ({time.time()-t0:.1f}s)',flush=True)
for r in [768,640,512,384]:
    t0=time.time(); fac=build(r); tb=time.time()-t0
    t1=time.time(); p=ppl(ids,fac); print(f'ASVD r={r:3d}: PPL={p:.4f} d={100*(p/base-1):+.1f}% (build {tb:.1f}s fwd {time.time()-t1:.1f}s)',flush=True)
    del fac
