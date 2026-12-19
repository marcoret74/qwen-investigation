import argparse, json, math, os, sys, numpy as np, torch
sys.path.insert(0,'/home/marco/source/repos/aquifer/tools')
from oracle_qwen import Qwen, Tokenizer
from check_pack import dequant_affine
import importlib.util
spec=importlib.util.spec_from_file_location('pa','/home/marco/source/repos/aquifer/tools/ppl_artifact.py')
pa=importlib.util.module_from_spec(spec); spec.loader.exec_module(pa)

MODEL='/tmp/opencode/oracle_qwen05'
ART='/home/marco/aquifer/models/qwen05_affine'
cfg=json.load(open(os.path.join(MODEL,'config.json')))
tok=Tokenizer(os.path.join(MODEL,'tokenizer.json'))
art=pa.Artefacto(ART)
N,K=151936,896
emb_bf16=torch.from_numpy((np.memmap(ART+'/embed.bf16',dtype=np.uint16,mode='r',shape=(N,K)).astype(np.uint32)<<16).view(np.float32).copy())
# int4 from LINEARA via art.get
emb_i4=art.get('model.embed_tokens.weight')
q8=np.memmap('/tmp/opencode/aquifer_qembed/art_qwen05_i8/embed.i8',dtype=np.int8,mode='r',shape=(N,K))
s8=np.memmap('/tmp/opencode/aquifer_qembed/art_qwen05_i8/embed.s8',dtype=np.float32,mode='r',shape=(N,))
emb_i8=torch.from_numpy((q8.astype(np.float32)*s8[:,None]))

def make(embed):
    m=Qwen(MODEL,cfg); m.lowmem=True; m.quant=False
    def w(name):
        if name=='embed_tokens.weight': return embed
        return art.get('model.'+name)
    m.w=w
    m.wb=lambda nombre: (art.get('model.'+nombre) if art.tiene('model.'+nombre) else None)
    return m

def ppl_for(m, ids):
    with torch.no_grad():
        _, lg, _ = m.forward(ids)
    lp=torch.log_softmax(lg.float(),-1)
    nll=[-lp[t,ids[t+1]].item() for t in range(len(ids)-1)]
    mitad=len(ids)//2
    seg=float(sum(nll[mitad:])); n=len(ids)-1-mitad
    return math.exp(seg/max(1,n))

for corpus in sys.argv[1:]:
    txt=open(corpus,encoding='utf-8').read()
    ids=tok.encode(txt, allow_special=False)[:512]
    print(f"== {os.path.basename(corpus)} tokens={len(ids)}")
    for name,emb in [('bf16',emb_bf16),('int8',emb_i8),('int4',emb_i4)]:
        m=make(emb)
        p=ppl_for(m,ids)
        print(f"  {name:5s} PPL={p:.4f}", flush=True)
