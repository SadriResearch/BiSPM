"""Reconstruct out-of-fold scores and paired, fixed-prediction group intervals. No training."""
from pathlib import Path
import json, hashlib
import numpy as np
root=Path(__file__).resolve().parent
def read(f): return json.loads(f.read_text())
def check(ok,what):
    if not ok: raise ValueError(what)
c=read(root/'frozen/config.json')
for mode in ('heterogeneous','homogeneous'):
    d=root/'source'/mode
    for k,h in read(d/'MODE_COMPLETE.json')['files_sha256'].items():
        if k in ['RESULT.json','ROW_KEYS.json','predictions.npz','FOLDS_USED.json']:
            check(hashlib.sha256((d/k).read_bytes()).hexdigest()==h,k)
    keys=read(d/'ROW_KEYS.json')
    check(len(keys)==17920 and set(map(tuple,keys))=={(m,g,r) for m in c['models'] for g in range(256) for r in range(10)},'keys')
    y=np.array([c['models'].index(k[0]) for k in keys])
    g=np.array([k[1] for k in keys])
    mapping=read(d/'FOLDS_USED.json')
    fold=np.array([mapping[str(i)] for i in g])
    check(np.bincount(fold).tolist()==[3640,3570,3570,3570,3570],'fold sizes')
    rec=read(d/'RESULT.json')
    ix=np.random.default_rng(c['bootstrap_seed']).integers(0,256,(5000,256))
    L={}; B={}; A={}
    ax=np.random.default_rng(20261011).integers(0,256,(5000,256))
    print(mode)
    with np.load(d/'predictions.npz',allow_pickle=False) as z:
        for name in z.files:
            p=z[name]
            check(p.shape==(len(y),7) and np.isfinite(p).all() and p.min()>=0 and np.allclose(p.sum(1),1),'probabilities')
            a=p.argmax(1)
            p=np.maximum(p,c['probability_floor']); p/=p.sum(1,keepdims=True)
            loss=-np.log(p[np.arange(len(y)),y])
            L[name]=loss.mean()
            check(abs(L[name]-rec['losses'][name])<1e-12,name)
            B[name]=(np.bincount(g,weights=loss)/70)[ix].mean(1)
            A[name]=(np.bincount(g,weights=loss)/70)[ax].mean(1)
            print(name,round(L[name],7),round((a==y).mean(),6))
            if name in ('joint','benchmark'):
                print('Confusion counts',np.bincount(7*y+a,minlength=49).reshape(7,7).tolist())
        print('Exact match of broader and benchmark by fold:',[np.array_equal(z['broader'][fold==i],z['benchmark'][fold==i]) for i in range(5)])
    for x,t in [('standard','joint'),('best_single','joint'),('repeated','joint'),('SD','joint'),('SC10','joint'),('DC10','joint'),('joint','broader'),('broader','benchmark'),('joint','nonlinear_joint')]:
        samples=A if x in ('SD','SC10','DC10') else B
        print(x,'minus',t,round(L[x]-L[t],7),np.quantile(samples[x]-samples[t],[.025,.975]))
    for b in ('benchmark','broader'):
        k=(L['standard']-L['joint'])/(L['standard']-L[b])
        den=B['standard']-B[b]; ok=den>0
        ci=np.quantile((B['standard']-B['joint'])[ok]/den[ok],[.025,.975])
        if b=='benchmark': check(abs(k-rec['gate']['K'])<1e-12 and np.allclose(ci,rec['K_interval_conditional'],atol=1e-12,rtol=0),'K')
        print('Reference',b,'R',1-L['joint']/L['standard'],'K',k,'CI',ci,'undefined',sum(~ok))
