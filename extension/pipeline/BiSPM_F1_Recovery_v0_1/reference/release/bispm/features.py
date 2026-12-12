import numpy as np
from .measurement import check_counts,first_crossing
SETS={'standard':(), 'S':('S',), 'D':('D',), 'C10':('C10',), 'SD':('S','D'), 'SC10':('S','C10'), 'DC10':('D','C10'), 'joint':('S','D','C10')}
DIMS={'standard':8,'S':10,'D':10,'C10':16,'SD':12,'SC10':18,'DC10':18,'joint':20,'repeated':16,'broader':112}

def build_sets(b,n=60):
    if set(b)!={'B','C'}:raise ValueError('directions/whitelist')
    result={k:[] for k in DIMS};extra=[]
    for direction in ['B','C']:
        v=b[direction]
        if set(v)!={'endpoints','naive','relearn'}:raise ValueError('behavioral whitelist')
        e=check_counts(v['endpoints'],(n,5,3)).mean(0)/20
        naive=check_counts(v['naive'],(n,10,3));relearn=check_counts(v['relearn'],(n,10,3))
        yn,dn=first_crossing(naive[:,:,0]);yr,dr=first_crossing(relearn[:,:,0])
        fam={'S':[e[4,0]-e[1,0]],'D':[e[3,0]-e[2,0]],'C10':[yn.mean()/100,dn.mean(),(yn-yr).mean()/100,(dr-dn).mean()]}
        std=e[:2,:2].ravel().tolist()
        for name,fs in SETS.items():result[name]+=std+[x for f in fs for x in fam[f]]
        result['repeated']+=std+e[2:4,:2].ravel().tolist()
        result['broader']+=e[:,:2].ravel().tolist()+(naive.mean(0)[:,:2]/20).ravel().tolist()+(relearn.mean(0)[:,:2]/20).ravel().tolist()
        extra +=fam['S']+fam['D']+fam['C10']
    result['broader']+=extra
    for k in result:
        result[k]=np.array(result[k],float)
        if result[k].shape!=(DIMS[k],) or not np.isfinite(result[k]).all() or np.any(np.abs(result[k])>1+1e-12):raise AssertionError('feature bounds/dimensions')
    return result
