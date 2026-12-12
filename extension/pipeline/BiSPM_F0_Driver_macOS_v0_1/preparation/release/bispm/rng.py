import hashlib,json
import numpy as np

def stream(seed,*keys):
    # UTF-8 compact JSON ordered array; SHA256 -> unsigned little-endian integer.
    raw=json.dumps([int(seed),*keys],ensure_ascii=True,separators=(',',':')).encode('utf-8')
    return np.random.Generator(np.random.PCG64(int.from_bytes(hashlib.sha256(raw).digest(),'little')))

def base_draws(c):
    return [{k:float(stream(c['master_seed'],'base',g,k).uniform(*v)) for k,v in c['domains'].items()} for g in range(c['base_draws'])]

def participants(base,c,model,g,repeat,mode):
    if mode not in ('homogeneous','heterogeneous'):raise ValueError('mode')
    n=c['participants'];p={};report=[];s=np.sqrt(np.log1p(c['jitter_cv']**2))
    for k,(lo,hi) in c['domains'].items():
        raw=np.array([base[k]*np.exp(stream(c['master_seed'],model,g,mode,repeat,i,'shared','jitter',k).normal(-s*s/2,s)) for i in range(n)]) if mode=='heterogeneous' else np.full(n,base[k])
        p[k]=np.clip(raw,lo,hi)
        report.append(dict(parameter=k,mean=float(p[k].mean()),realized_cv=float(p[k].std(ddof=1)/p[k].mean()),lower_clip_fraction=float((raw<lo).mean()),upper_clip_fraction=float((raw>hi).mean())))
    return p,report
