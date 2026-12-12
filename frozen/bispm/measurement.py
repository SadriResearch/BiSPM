from copy import deepcopy
from math import comb
import numpy as np
from . import legacy_model as legacy

def equal_state(a,b):
    if set(a)!=set(b):raise AssertionError('state keys mutated')
    for k in a:
        if isinstance(a[k],dict):equal_state(a[k],b[k])
        elif not np.array_equal(a[k],b[k]):raise AssertionError('state mutated: '+k)

def invariant_read(state,reader,*args,**kwargs):
    before=deepcopy(state);result=reader(state,*args,**kwargs);equal_state(before,state);return result

def sample_block(state,c,noise_rng,category_rng,target,suppressed=False):
    def read(st):
        n=len(st['weights']);nr=c['responses_per_block']
        noise=np.stack([r.normal(0,c['readout_sigma'],(nr,2)) for r in noise_rng])
        q=legacy.probabilities(st['weights'],st['matches'],noise,c,suppress=1-target if suppressed else None)
        u=np.stack([r.random(nr) for r in category_rng]);y=legacy.categorical(q,u)
        # Behavioral category order is target, competitor, omission.
        counts=np.stack([(y==j).sum(1) for j in (target,1-target,2)],axis=-1)
        return counts
    return invariant_read(state,read)

def check_counts(a,shape):
    a=np.asarray(a)
    if a.shape!=shape or not np.issubdtype(a.dtype,np.integer) or np.any(a<0) or not np.all(a.sum(-1)==20):raise ValueError('invalid or missing categorical counts')
    return a

def first_crossing(counts):
    a=np.asarray(counts)
    if a.ndim!=2 or a.shape[1]!=10 or not np.issubdtype(a.dtype,np.integer) or np.any((a<0)|(a>20)):raise ValueError('invalid block correct counts')
    passed=a>=17;pair=passed[:,1:]&passed[:,:-1];delta=pair.any(1).astype(int)
    return np.where(delta,(pair.argmax(1)+2)*10,100),delta

def ratio(numerator,denominator):
    if not np.isfinite(numerator) or not np.isfinite(denominator) or denominator<0:raise ValueError('invalid diagnostic')
    if denominator==0:
        if numerator!=0:raise ValueError('nonzero numerator without eligible events')
        return dict(numerator=0,denominator=0,value=None,status='unavailable')
    return dict(numerator=float(numerator),denominator=int(denominator),value=float(numerator/denominator),status='available')

def format_ratio(r):
    return f"unavailable (denominator={r['denominator']})" if r['status']=='unavailable' else f"{r['value']:g} (denominator={r['denominator']})"

def binomial_tail(p):
    if not 0<=p<=1:raise ValueError('p')
    return sum(comb(20,j)*p**j*(1-p)**(20-j) for j in range(17,21))

def poisson_tail(p):
    p=np.asarray(p,float)
    if p.shape!=(20,) or not np.isfinite(p).all() or np.any((p<0)|(p>1)):raise ValueError('probabilities')
    dist=np.array([1.])
    for v in p:dist=np.convolve(dist,[1-v,v])
    return float(dist[17:].sum())

def crossing_probability(path):
    if len(path)!=10:raise ValueError('ten blocks required')
    u,v=1.,0.
    for p in path:
        q=binomial_tail(p);u,v=(u+v)*(1-q),u*q
    return 1-u-v

def calibration(seed=505004,n=10000):
    from .rng import stream
    paths={f'constant_{p}':[p]*10 for p in [1/3,.5,.85,.95]}
    paths.update(increasing=[.5+.045*k for k in range(10)],decreasing=[.95-.045*k for k in range(10)],alternating=[.6,.95]*5)
    rows=[]
    for name,path in paths.items():
        r=stream(seed,'software_control',name);counts=(r.random((n,10,20))<np.array(path)[None,:,None]).sum(-1)
        observed=float(first_crossing(counts)[1].mean());exact=crossing_probability(path)
        rows.append(dict(control=name,exact=exact,observed=observed,error=abs(observed-exact),passed=abs(observed-exact)<=.02))
    return rows
