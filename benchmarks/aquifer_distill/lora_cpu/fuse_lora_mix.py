import os, shutil, json, sys, numpy as np, torch
sys.path.insert(0,'/home/marco/source/repos/aquifer/tools')
import importlib.util
spec=importlib.util.spec_from_file_location('pq','/home/marco/source/repos/aquifer/tools/pack_qwen.py')
pq=importlib.util.module_from_spec(spec); spec.loader.exec_module(pq)
spec2=importlib.util.spec_from_file_location('pa','/home/marco/source/repos/aquifer/tools/ppl_artifact.py')
pa=importlib.util.module_from_spec(spec2); spec2.loader.exec_module(pa)
SRC='/home/marco/aq-models/qwen05_affine'
DST='/tmp/opencode/aquifer_lora/art_qwen05_lora_mix'
LORA='/tmp/opencode/aquifer_lora/lora_qwen05_mix.pt'
os.makedirs(DST,exist_ok=True)
art=pa.Artefacto(SRC)
loras=torch.load(LORA,map_location='cpu')
rank=2
# parse index lines
lines=[]
for line in open(SRC+'/index.txt'):
    f=line.split()
    if f: lines.append(f)
def align(n,a=64): return (n+a-1)&~(a-1)
ow_raw=(SRC+'/weights.bin'); os_raw=(SRC+'/scales.bin')
fw=open(DST+'/weights.bin','wb'); fs=open(DST+'/scales.bin','wb')
idx={}
for f in lines:
    if f[0]!='LINEARA': continue
    name=f[1]; N,K,off,pb,so,mo=map(int,f[2:8]); G=K//32
    wbytes=open(ow_raw,'rb').read() if False else None
    sbytes=open(os_raw,'rb').read() if False else None
    # use memmaps outside? okay read per tensor
    wm=np.memmap(ow_raw,dtype=np.uint8,mode='r'); sm=np.memmap(os_raw,dtype=np.uint8,mode='r')
    key=name.replace('model.','',1)
    if '.mlp.' in key and key in loras:
        W=art.get(name).numpy().astype(np.float32)
        A=loras[key]['A'].numpy().astype(np.float32); B=loras[key]['B'].numpy().astype(np.float32)
        delta=(B@A)*(1.0/rank)
        if delta.shape!=W.shape: raise RuntimeError((key,delta.shape,W.shape))
        pk,sc,mn,err=pq.quantize_affine(W+delta,group=32)
        sc16=sc.astype(np.float16); mn16=mn.astype(np.float16)
        packed=pk.astype(np.uint8); scales=sc16.view(np.uint8); mins=mn16.view(np.uint8)
        print(f'{key:42s} fused delta_norm={np.linalg.norm(delta):.4f} err={err:.4f}',flush=True)
    else:
        packed=wm[off:off+pb]; scales=sm[so:so+N*G*2]; mins=sm[mo:mo+N*G*2]
    ow=align(fw.tell()); fw.write(b'\0'*(ow-fw.tell())); fw.write(packed.tobytes())
    os_=align(fs.tell()); fs.write(b'\0'*(os_-fs.tell())); fs.write(scales.tobytes())
    om_=align(fs.tell()); fs.write(b'\0'*(om_-fs.tell())); fs.write(mins.tobytes())
    idx[name]=dict(N=N,K=K,off=ow,pb=len(packed.tobytes()),so=os_,mo=om_)
fw.close(); fs.close()
# index
out=[]
for f in lines:
    if f[0]=='LINEARA':
        m=idx[f[1]]
        out.append(f"LINEARA {f[1]} {m['N']} {m['K']} {m['off']} {m['pb']} {m['so']} {m['mo']}")
    else:
        out.append(' '.join(f))
open(DST+'/index.txt','w').write('\n'.join(out)+'\n')
shutil.copyfile(SRC+'/aux.bin',DST+'/aux.bin')
shutil.copyfile(SRC+'/model.txt',DST+'/model.txt')
for f in ('embed.i8','embed.s8','tokenizer.json'):
    src=SRC+'/'+f; dst=DST+'/'+f
    if os.path.exists(src) and not os.path.lexists(dst): shutil.copyfile(src,dst)
# copy manifest if exists
if os.path.exists(SRC+'/manifest.json'): shutil.copyfile(SRC+'/manifest.json',DST+'/manifest.json')
print('listo',DST, 'weights',os.path.getsize(DST+'/weights.bin'),'scales',os.path.getsize(DST+'/scales.bin'),flush=True)
