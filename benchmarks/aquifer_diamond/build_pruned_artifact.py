#!/usr/bin/env python3
"""Crea un artefacto Aquifer reducido: permuta grupos de 32 neuronas MLP por
score y conserva las primeras G_active grupos como prefijo contiguo.
No recuantiza: reordena filas (gate/up) y grupos de columnas (down) exactos.
Uso: build_pruned_artifact.py --model DIR --out DIR --pct 90 [--score energy|pca]
"""
import argparse, json, os, sys, shutil
import numpy as np

def align(n, a=64):
    return (n + a - 1) & ~(a - 1)

def parse_index(path):
    entries=[]; lines=[]
    for line in open(path):
        f=line.split()
        if not f: continue
        lines.append(f)
        if f[0]=='LINEARA':
            lines[-1]=f
    return lines

def get_lin(lines):
    d={}
    for f in lines:
        if f[0]=='LINEARA':
            name=f[1]; N,K,off,pb,so,mo=map(int,f[2:8])
            d[name]=dict(N=N,K=K,off=off,pb=pb,so=so,mo=mo)
    return d

class Art:
    def __init__(self, d):
        self.d=d
        self.w=np.memmap(os.path.join(d,'weights.bin'),dtype=np.uint8,mode='r')
        self.s=np.memmap(os.path.join(d,'scales.bin'),dtype=np.uint8,mode='r')
        self.lin=get_lin(parse_index(os.path.join(d,'index.txt')))
    def dequant(self, name):
        m=self.lin[name]; N,K,G=m['N'],m['K'],m['K']//32
        pk=np.asarray(self.w[m['off']:m['off']+m['pb']]).reshape(N,K//2)
        q=np.empty((N,K),dtype=np.float32)
        q[:,0::2]=(pk & 0x0F).astype(np.float32)
        q[:,1::2]=((pk>>4)&0x0F).astype(np.float32)
        sc=np.frombuffer(self.s[m['so']:m['so']+N*G*2],dtype=np.float16).astype(np.float32).reshape(N,G,1)
        mn=np.frombuffer(self.s[m['mo']:m['mo']+N*G*2],dtype=np.float16).astype(np.float32).reshape(N,G,1)
        return (q.reshape(N,G,K//G)*sc+mn).reshape(N,K), pk, sc.reshape(N,G), mn.reshape(N,G), m

def score_groups(art, L, method):
    p=f'model.layers.{L}.mlp.'
    Wg,pkg,sg,mg,_=art.dequant(p+'gate_proj.weight')
    Wu,pku,su,mu,_=art.dequant(p+'up_proj.weight')
    Wd,pkd,sd,md,mdict=art.dequant(p+'down_proj.weight')  # [H, INTER]
    INTER=Wg.shape[0]
    if method=='energy':
        ng=np.linalg.norm(Wg,axis=1); nu=np.linalg.norm(Wu,axis=1); nd=np.linalg.norm(Wd,axis=0)
        ne=ng*nu*nd
        gs=ne.reshape(INTER//32,32).sum(axis=1)
    elif method=='pca':
        # como build_diamond: proyectar neuronas de gate centradas en el 1er eje
        Wc=Wg-Wg.mean(axis=0,keepdims=True)
        cov=(Wc.T@Wc)/Wg.shape[0]
        ev,evec=np.linalg.eigh(cov)
        v1=evec[:,-1].astype(np.float32)
        if (Wc@v1).mean()<0: v1=-v1
        proj=np.abs(Wc@v1)
        gs=proj.reshape(INTER//32,32).mean(axis=1)
    elif method=='pca_signed':
        Wc=Wg-Wg.mean(axis=0,keepdims=True)
        cov=(Wc.T@Wc)/Wg.shape[0]
        ev,evec=np.linalg.eigh(cov)
        v1=evec[:,-1].astype(np.float32)
        if (Wc@v1).mean()<0: v1=-v1
        proj=(Wc@v1)
        gs=proj.reshape(INTER//32,32).mean(axis=1)
    elif method=='weight_energy':
        # solo ||down_col||^2 (energia de salida)
        nd=np.linalg.norm(Wd,axis=0)
        gs=(nd**2).reshape(INTER//32,32).sum(axis=1)
    elif method=='down':
        nd=np.linalg.norm(Wd,axis=0)
        gs=nd.reshape(INTER//32,32).sum(axis=1)
    elif method=='random':
        gs=np.random.default_rng(1234+L).random(INTER//32)
    else: raise ValueError(method)
    order=np.argsort(-gs)  # grupos top primero
    return order, gs

def main():
    ap=argparse.ArgumentParser()
    ap.add_argument('--model',required=True); ap.add_argument('--out',required=True)
    ap.add_argument('--pct',type=float,default=90.0); ap.add_argument('--score',default='energy')
    ap.add_argument('--keep-embed',default='bf16',choices=['bf16','symlink_i8'])
    a=ap.parse_args()
    os.makedirs(a.out,exist_ok=True)
    art=Art(a.model)
    cfg={}
    for line in open(os.path.join(a.model,'model.txt')):
        f=line.split()
        if len(f)==2: cfg[f[0]]=f[1]
    NLY=int(cfg['NLY']); INTER=int(cfg['INTER']); G=INTER//32
    G_act=max(2,int(round(INTER*a.pct/100.0/64.0))*2)  # multiplo de 64 neuronas
    print(f'model={a.model} pct={a.pct} score={a.score} G={G} -> G_act={G_act} INTER_new={G_act*32}')
    # ordenes por capa
    orders={}; scores={}
    for L in range(NLY):
        order,gs=score_groups(art,L,a.score); orders[L]=order; scores[L]=gs
        print(f'  L{L:02d} top groups {order[:5].tolist()} score range {gs.min():.3f}..{gs.max():.3f}')
    # escribir nuevos weights/scales
    fw=open(os.path.join(a.out,'weights.bin'),'wb'); fs=open(os.path.join(a.out,'scales.bin'),'wb')
    newlin={}
    orig_lines=parse_index(os.path.join(a.model,'index.txt'))
    def write_tensor(name, packed, scales_u16, mins_u16):
        # scales_u16/mins_u16 arrays shape (N,G) fp16 dtype uint16
        ow=align(fw.tell()); fw.write(b'\0'*(ow-fw.tell())); fw.write(packed.tobytes())
        os_=align(fs.tell()); fs.write(b'\0'*(os_-fs.tell())); fs.write(scales_u16.tobytes())
        om_=align(fs.tell()); fs.write(b'\0'*(om_-fs.tell())); fs.write(mins_u16.tobytes())
        N,K=packed.shape[0], packed.shape[1]*2
        newlin[name]=dict(N=N,K=K,off=ow,pb=int(packed.size),so=os_,mo=om_)
    # iterate original LINEARA lines to preserve order
    for f in orig_lines:
        if f[0]!='LINEARA': continue
        name=f[1]; m=art.lin[name]; N,K=m['N'],m['K']
        base=name.split('.mlp.')[0]+'.mlp.' if '.mlp.' in name else ''
        is_mlp=name.startswith('model.layers.') and '.mlp.' in name
        suf=name.split('.mlp.')[1] if is_mlp else None
        if not is_mlp:
            pk=np.asarray(art.w[m['off']:m['off']+m['pb']]).reshape(N,K//2)
            sc=np.frombuffer(art.s[m['so']:m['so']+N*K//32*2],dtype=np.uint16).reshape(N,K//32)
            mn=np.frombuffer(art.s[m['mo']:m['mo']+N*K//32*2],dtype=np.uint16).reshape(N,K//32)
            write_tensor(name, pk, sc, mn)
            continue
        L=int(name.split('.')[2]); order=orders[L]; sel=order[:G_act]
        if suf in ('gate_proj.weight','up_proj.weight'):
            row_idx=np.concatenate([np.arange(g*32,(g+1)*32) for g in sel])
            allpk=np.asarray(art.w[m['off']:m['off']+m['pb']]).reshape(N,K//2)
            allsc=np.frombuffer(art.s[m['so']:m['so']+N*K//32*2],dtype=np.uint16).reshape(N,K//32)
            allmn=np.frombuffer(art.s[m['mo']:m['mo']+N*K//32*2],dtype=np.uint16).reshape(N,K//32)
            write_tensor(name, allpk[row_idx], allsc[row_idx], allmn[row_idx])
        elif suf=='down_proj.weight':
            Gall=K//32
            sel_groups=order[:G_act]
            allpk=np.asarray(art.w[m['off']:m['off']+m['pb']]).reshape(N,Gall,16)
            allsc=np.frombuffer(art.s[m['so']:m['so']+N*Gall*2],dtype=np.uint16).reshape(N,Gall)
            allmn=np.frombuffer(art.s[m['mo']:m['mo']+N*Gall*2],dtype=np.uint16).reshape(N,Gall)
            pk=allpk[:,sel_groups,:].reshape(N,G_act*16)
            sc=allsc[:,sel_groups]; mn=allmn[:,sel_groups]
            write_tensor(name, pk, sc, mn)
        else:
            raise RuntimeError(name)
    fw.close(); fs.close()
    # aux.bin copy
    shutil.copyfile(os.path.join(a.model,'aux.bin'), os.path.join(a.out,'aux.bin'))
    # embed
    if a.keep_embed=='bf16':
        ep=os.path.join(a.out,'embed.bf16')
        if os.path.lexists(ep): os.remove(ep)
        os.symlink(os.path.join(a.model,'embed.bf16'), ep)
        for fn in ['embed.i8','embed.s8']:
            p=os.path.join(a.out,fn)
            if os.path.lexists(p): os.remove(p)
    # write index.txt preserving AUX/EMBED lines offsets (aux.bin identical)
    out_lines=[]
    for f in orig_lines:
        if f[0]=='LINEARA':
            m=newlin[f[1]]
            out_lines.append(f'LINEARA {f[1]} {m["N"]} {m["K"]} {m["off"]} {m["pb"]} {m["so"]} {m["mo"]}')
        else:
            out_lines.append(' '.join(f))
    open(os.path.join(a.out,'index.txt'),'w').write('\n'.join(out_lines)+'\n')
    # model.txt with INTER reduced
    cfg2=dict(cfg); cfg2['INTER']=str(G_act*32)
    order_keys=['H','NLY','NH','NKV','INTER','V','EPS','THETA','DH']
    with open(os.path.join(a.out,'model.txt'),'w') as fm:
        for k in order_keys:
            if k in cfg2: fm.write(f'{k} {cfg2[k]}\n')
    for fn in ['tokenizer.json','config.json','manifest.json']:
        src=os.path.join(a.model,fn); dst=os.path.join(a.out,fn)
        if os.path.exists(src) and not os.path.lexists(dst): os.symlink(src,dst)
    # save permutation metadata for possible engine use
    json.dump({'model':a.model,'pct':a.pct,'score':a.score,'groups_orig':G,'groups_active':G_act,
               'orders':{str(L):orders[L].tolist() for L in range(NLY)}},
              open(os.path.join(a.out,'prune_meta.json'),'w'))
    total=os.path.getsize(os.path.join(a.out,'weights.bin'))+os.path.getsize(os.path.join(a.out,'scales.bin'))
    print(f'listo {a.out}: weights+scales {total/1e6:.1f} MB')

if __name__=='__main__':
    main()
