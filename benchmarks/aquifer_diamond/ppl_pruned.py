import json, math, os, sys, numpy as np, torch, importlib.util
sys.path.insert(0,'/home/marco/source/repos/aquifer/tools')
from oracle_qwen import Qwen, Tokenizer
spec=importlib.util.spec_from_file_location('pa','/home/marco/source/repos/aquifer/tools/ppl_artifact.py')
pa=importlib.util.module_from_spec(spec); spec.loader.exec_module(pa)
MODEL='/tmp/opencode/oracle_qwen05'
cfg=json.load(open(MODEL+'/config.json')); tok=Tokenizer(MODEL+'/tokenizer.json')
N,K=151936,896
orig_emb=np.memmap('/home/marco/aquifer/models/qwen05_affine/embed.bf16',dtype=np.uint16,mode='r',shape=(N,K))
emb_bf16=torch.from_numpy((np.asarray(orig_emb).astype(np.uint32)<<16).view(np.float32).copy())
def ppl_art(art_path, ids):
    art=pa.Artefacto(art_path)
    m=Qwen(MODEL,cfg); m.lowmem=True; m.quant=False
    def w(name):
        if name=='embed_tokens.weight': return emb_bf16
        return art.get('model.'+name)
    m.w=w; m.wb=lambda nombre: (art.get('model.'+nombre) if art.tiene('model.'+nombre) else None)
    with torch.no_grad(): _,lg,_=m.forward(ids)
    lp=torch.log_softmax(lg.float(),-1)
    nll=[-lp[t,ids[t+1]].item() for t in range(len(ids)-1)]
    start=len(ids)//2
    seg=float(sum(nll[start:])); n=len(ids)-1-start
    return math.exp(seg/max(1,n))
corpora=[]
for f in ['/tmp/opencode/qwenembed_tmp/corpus_es.txt','/tmp/opencode/qwenembed_tmp/corpus_en.txt']:
    corpora.append((os.path.basename(f), tok.encode(open(f,encoding='utf-8').read(), allow_special=False)[:512]))
arts=sys.argv[1:]
for art_path in arts:
    print('==', art_path, flush=True)
    for name,ids in corpora:
        print(f'  {name}: PPL={ppl_art(art_path,ids):.4f}', flush=True)
