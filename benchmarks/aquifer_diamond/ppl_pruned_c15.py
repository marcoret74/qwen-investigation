import json, math, os, sys, numpy as np, torch, importlib.util
sys.path.insert(0,'/home/marco/source/repos/aquifer/tools')
from oracle_qwen import Qwen, Tokenizer
spec=importlib.util.spec_from_file_location('pa','/home/marco/source/repos/aquifer/tools/ppl_artifact.py')
pa=importlib.util.module_from_spec(spec); spec.loader.exec_module(pa)
MODEL='/tmp/opencode/oracle_coder15'
cfg=json.load(open(MODEL+'/config.json')); tok=Tokenizer(MODEL+'/tokenizer.json')
ORIG='/home/marco/source/repos/caudal/build/coder15_affine'
N,K=151936,1536
em=np.memmap(ORIG+'/embed.bf16',dtype=np.uint16,mode='r',shape=(N,K))
emb=torch.from_numpy((np.asarray(em).astype(np.uint32)<<16).view(np.float32).copy())
def ppl_art(art_path, ids):
    art=pa.Artefacto(art_path)
    m=Qwen(MODEL,cfg); m.lowmem=True; m.quant=False
    def w(name):
        if name=='embed_tokens.weight': return emb
        return art.get('model.'+name)
    m.w=w; m.wb=lambda nombre: (art.get('model.'+nombre) if art.tiene('model.'+nombre) else None)
    with torch.no_grad(): _,lg,_=m.forward(ids)
    lp=torch.log_softmax(lg.float(),-1)
    nll=[-lp[t,ids[t+1]].item() for t in range(len(ids)-1)]
    start=len(ids)//2
    return math.exp(float(sum(nll[start:]))/max(1,len(ids)-1-start))
corp=[(name,tok.encode(open(f,encoding='utf-8').read(),allow_special=False)[:512])
      for name,f in [('ES','/tmp/opencode/qwenembed_tmp/corpus_es.txt'),('EN','/tmp/opencode/qwenembed_tmp/corpus_en.txt')]]
for art_path in sys.argv[1:]:
    print('==',art_path,flush=True)
    for name,ids in corp:
        print(f'  {name}: PPL={ppl_art(art_path,ids):.4f}',flush=True)
