import numpy as np, os, sys, time
for name, d in [('qwen05','/home/marco/aquifer/models/qwen05_affine'),
                ('coder15','/home/marco/source/repos/caudal/build/coder15_affine')]:
    N,K = (151936,896) if name=='qwen05' else (151936,1536)
    src=os.path.join(d,'embed.bf16')
    print('==',name, 'reading', src, flush=True)
    emb=np.memmap(src,dtype=np.uint16,mode='r',shape=(N,K))
    outdir='/tmp/opencode/aquifer_qembed/art_'+name+'_i8'
    os.makedirs(outdir,exist_ok=True)
    # sample error on 500 random rows first
    rng=np.random.default_rng(1); rows=rng.choice(N,500,replace=False)
    cos=[]; rel=[]; mx=[]
    for t in rows:
        x=(emb[t].astype(np.uint32)<<16).view(np.float32)
        s=np.abs(x).max()/127.0
        q=np.clip(np.rint(x/s),-127,127).astype(np.int8)
        y=q.astype(np.float32)*s
        nx=np.linalg.norm(x); ny=np.linalg.norm(y)
        cos.append(float(x@y/(nx*ny+1e-12))); rel.append(float(ny/(nx+1e-12)-1))
        mx.append(float(np.max(np.abs(x-y))/(np.max(np.abs(x))+1e-12)))
    print(f'  cos mean={np.mean(cos):.7f} min={np.min(cos):.7f} rel={np.mean(rel):+.6f} maxabs={np.mean(mx):.4f}', flush=True)
    t0=time.time()
    with open(os.path.join(outdir,'embed.i8'),'wb') as fq, open(os.path.join(outdir,'embed.s8'),'wb') as fs:
        for r0 in range(0,N,4096):
            x=(emb[r0:r0+4096].astype(np.uint32)<<16).view(np.float32)
            s=np.maximum(np.abs(x).max(axis=1)/127.0, 1e-12).astype(np.float32)
            q=np.clip(np.rint(x/s[:,None]),-127,127).astype(np.int8)
            fq.write(q.tobytes()); fs.write(s.tobytes())
    print(f'  wrote in {time.time()-t0:.1f}s  i8={os.path.getsize(os.path.join(outdir,"embed.i8"))/1e6:.1f}MB scales={os.path.getsize(os.path.join(outdir,"embed.s8"))/1e6:.2f}MB', flush=True)
    for fn in ['weights.bin','scales.bin','aux.bin','index.txt','model.txt']:
        dst=os.path.join(outdir,fn)
        if not os.path.exists(dst): os.symlink(os.path.join(d,fn), dst)
