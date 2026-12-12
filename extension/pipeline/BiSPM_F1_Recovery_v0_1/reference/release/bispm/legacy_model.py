"""Draft 0.4.1 E1-E7. No classifier or Stage B experiment is implemented."""
import itertools
import numpy as np

LTD = {'M3', 'M3b', 'M4'}
COMMON = ['theta_p', 'eta_p', 'sigma', 'rho']
PARAMETERS = ['theta_d','theta_p','eta_d','eta_p','sigma','rho','decay','capacity','phi','pbg']
ACTIVE = {m: COMMON + extras for m, extras in {
 'M1': [], 'M2': ['decay'], 'M3': ['theta_d','eta_d'],
 'M3b': ['theta_d','eta_d','pbg'], 'M4': ['theta_d','eta_d','decay'],
 'M5': ['capacity'], 'M6': ['phi']}.items()}
ARMS = {'isolated_B':0, 'isolated_C':1, 'naive_B':2, 'naive_C':3,
        'relearn_B':4, 'relearn_C':5}
# Stage namespaces: uniform=0, stress=1, controls=2, software tests=9.
# Process: parameter=0, jitter=1, activation=2, background=3, readout=4, category=5.
def rng(c, stage, model_index, vector, participant, arm, process, mode=0):
    key = (stage,model_index,vector,participant,arm,process,mode)
    return np.random.Generator(np.random.PCG64(np.random.SeedSequence(c['master_seed'], spawn_key=key)))

def bounded(v, c, name='state'):
    if not np.all(np.isfinite(v)) or np.any(v < -c['bounds_tolerance']) or np.any(v > 1+c['bounds_tolerance']):
        raise AssertionError('A0: non-finite or unbounded '+name)
    return np.clip(v,0,1)

def plasticity(w, a, x, p, model):
    """E1 thresholds are postsynaptic; preactivity scales updates."""
    potentiation = p['eta_p'] * x * (1-w) * (a >= p['theta_p'])
    depression = p['eta_d'] * x * w * ((a >= p['theta_d']) & (a < p['theta_p'])) if model in LTD else np.zeros_like(w)
    return w + potentiation-depression, potentiation, depression

def train(w, m, target, p, model, eps, c):
    """One E2-E4 event, simultaneous old-state activity, then extra operation."""
    bounded(w,c,'input weight'); bounded(m,c,'input context')
    if model == 'M0':
        return w.copy(),m.copy(),np.zeros_like(w),np.zeros_like(w),np.zeros_like(w),np.zeros_like(w)
    k = 1-target
    raw = p['rho']*w[:,k]+eps
    if not np.all(np.isfinite(raw)): raise AssertionError('A0 non-finite pre-clip activity')
    a = np.ones_like(w); a[:,k] = np.clip(raw,0,1)
    v = w.copy(); pot=np.zeros_like(w); dep=np.zeros_like(w)
    for j in range(2): v[:,j],pot[:,j],dep[:,j] = plasticity(w[:,j],a[:,j],1,p,model)
    bounded(v,c,'intermediate weight')
    wn=v.copy()
    if model in {'M2','M4'}: wn *= (1-p['decay'])[:,None]
    if model=='M5':
        total=wn.sum(axis=1)
        scale=np.minimum(1,np.divide(p['capacity'],total,out=np.ones_like(total),where=total>0))
        wn *= scale[:,None]
    mn=m.copy()
    if model=='M6': mn[:,target]=1; mn[:,k]*=1-p['phi']
    return bounded(wn,c,'weight'),bounded(mn,c,'context'),a,pot,dep,wn-v

def retention_tick(w,m,p,model,x,eps_foreground,background_u,eps_background,c,original=0):
    """E5 operation test surface only; the Stage A study does not collect retention endpoints."""
    bounded(w,c,'input weight'); bounded(m,c,'input context')
    if not all(np.all(np.isfinite(v)) for v in [eps_foreground,background_u,eps_background]): raise AssertionError('A0 non-finite retention input')
    if model=='M0': return w.copy(),m.copy()
    v=w.copy(); mn=m.copy()
    if x>0:
        a=np.clip(x*p['rho']*w[:,original]+eps_foreground,0,1)
        v[:,original],_,_=plasticity(w[:,original],a,x,p,model)
    if model=='M3b':
        event=background_u<p['pbg']
        old=v.copy()
        for j in range(2):
            a=np.clip(c['background_input']*p['rho']*old[:,j]+eps_background[:,j],0,1)
            upd,_,_=plasticity(old[:,j],a,c['background_input'],p,model)
            v[:,j]=np.where(event,upd,old[:,j])
    bounded(v,c,'retention intermediate weight')
    if model in {'M2','M4'}: v*=(1-p['decay'])[:,None]
    if model=='M5':
        s=v.sum(axis=1); v*=np.minimum(1,np.divide(p['capacity'],s,out=np.ones_like(s),where=s>0))[:,None]
    if model=='M6':
        if x==c['similar_input']: mn[:,original]*=1-p['phi']
        elif x==c['dissimilar_input']: mn*= (1-.1*p['phi'])[:,None]
        elif x!=0: raise ValueError('unknown retention condition')
    return bounded(v,c),bounded(mn,c)

def probabilities(w,m,noise,c,suppress=None):
    """noise shape participants x trials x 2; omission is category 2."""
    z=np.empty(noise.shape[:-1]+(3,))
    z[...,:2]=c['gain']*(w*m)[:,None,:]+noise
    z[...,2]=c['omission_logit']
    if suppress is not None: z[...,suppress]=-np.inf
    e=np.exp(z-z.max(axis=-1,keepdims=True)); q=(1-c['lapse'])*e/e.sum(axis=-1,keepdims=True)+c['lapse']/3
    if not np.all(np.isfinite(q)) or not np.allclose(q.sum(axis=-1),1,atol=1e-12,rtol=0): raise AssertionError('A0 probabilities')
    return q

def categorical(q,u):
    y=(u[...,None] >= np.cumsum(q,axis=-1)).sum(axis=-1).astype(np.uint8)
    if np.any(y>2): raise AssertionError('A0 categorical response')
    return y

def crossing(correct,c):
    passed=correct>=c['correct_per_block']
    consecutive=passed[:,1:] & passed[:,:-1]
    observed=consecutive.any(axis=1)
    t=np.where(observed,(consecutive.argmax(axis=1)+2)*c['events_per_block'],c['horizon'])
    return t.astype(np.int16), (~observed).astype(np.uint8)

def block_success(p,c):
    from math import comb
    n=c['responses_per_block']; k=c['correct_per_block']
    return sum(comb(n,j)*p**j*(1-p)**(n-j) for j in range(k,n+1))

def exact_crossing(p,c):
    b=block_success(p,c); s0,s1=1.,0.
    for _ in range(c['horizon']//c['events_per_block']): s0,s1=(s0+s1)*(1-b),s0*b
    return 1-s0-s1

def parameter_vectors(c,model,mi,stress=False):
    mid={k:sum(v)/2 for k,v in c['domains'].items()}
    if not stress:
        for vi in range(c['uniform_vectors']):
            r=rng(c,0,mi,vi,0,0,0)
            yield vi,'uniform',{k:float(r.uniform(*c['domains'][k])) for k in PARAMETERS}
    else:
        vi=0
        for vals in itertools.product(*[c['domains'][k] for k in ACTIVE[model]]):
            p=dict(mid); p.update(zip(ACTIVE[model],vals)); yield vi,'corner',p; vi+=1
        yield vi,'midpoint',dict(mid); vi+=1
        limits=[]
        if model in LTD: limits.append(('eta_d',0.))
        if model in {'M2','M4'}: limits.append(('decay',0.))
        if model=='M3b': limits.append(('pbg',0.))
        if model=='M5': limits.append(('capacity',2.))
        if model=='M6': limits.append(('phi',0.))
        for k,v in limits:
            p=dict(mid);p[k]=v;yield vi,'limit_'+k,p;vi+=1

def participant_parameters(base,c,stage,mi,vi,mode):
    n=c['participants']; p={k:np.full(n,base[k]) for k in PARAMETERS}; metrics=[]
    if mode:
        s=np.sqrt(np.log1p(c['jitter_cv']**2))
        z=np.array([rng(c,stage,mi,vi,i,0,1,mode).normal(-s*s/2,s,len(PARAMETERS)) for i in range(n)])
        for j,k in enumerate(PARAMETERS):
            raw=base[k]*np.exp(z[:,j]); lo,hi=c['domains'][k]; p[k]=np.clip(raw,lo,hi)
            metrics.append({'parameter':k,'lower_clip_fraction':float(np.mean(raw<lo)), 'upper_clip_fraction':float(np.mean(raw>hi)),
                'realized_mean':float(p[k].mean()),'realized_cv':float(p[k].std(ddof=1)/p[k].mean())})
    return p,metrics

def simulate_arm(p,c,model,mi,vi,mode,stage,arm):
    """Save observed Y separately from every latent probability/state/update."""
    n=c['participants']; target=0 if arm.endswith('B') else 1; aid=ARMS[arm]
    isolated=arm.startswith('isolated'); relearn=arm.startswith('relearn')
    prefix=([target]*c['acquisition_events']+[1-target]*c['acquisition_events']) if relearn else []
    schedule=prefix+[target]*(c['acquisition_events'] if isolated else c['horizon'])
    nblocks=1 if isolated else c['horizon']//c['events_per_block']; nr=c['responses_per_block']
    eps=np.array([rng(c,stage,mi,vi,i,aid,2,mode).normal(0,p['sigma'][i],len(schedule)) for i in range(n)])
    noise=np.array([rng(c,stage,mi,vi,i,aid,4,mode).normal(0,c['readout_sigma'],(nblocks,nr,2)) for i in range(n)])
    u=np.array([rng(c,stage,mi,vi,i,aid,5,mode).random((nblocks,nr)) for i in range(n)])
    w=np.full((n,2),c['initial_weight']);m=np.full((n,2),c['initial_match'])
    ws=[w.copy()];ms=[m.copy()]; acts=[];pots=[];deps=[];extras=[];ys=[];qs=[];bi=0
    for ti,t in enumerate(schedule):
        w,m,a,po,de,ex=train(w,m,t,p,model,eps[:,ti],c)
        ws.append(w.copy());ms.append(m.copy());acts.append(a);pots.append(po);deps.append(de);extras.append(ex)
        if (isolated and ti+1==len(schedule)) or (not isolated and ti+1>len(prefix) and (ti+1-len(prefix))%c['events_per_block']==0):
            q=probabilities(w,m,noise[:,bi],c);ys.append(categorical(q,u[:,bi]));qs.append(q);bi+=1
    y=np.stack(ys,axis=1);q=np.stack(qs,axis=1);correct=(y==target).sum(axis=2)
    count=np.stack([(y==j).sum(axis=2) for j in range(3)],axis=-1)
    if not np.all(count.sum(axis=-1)==nr): raise AssertionError('A0 count inconsistency')
    behavioral={'responses':y,'counts':count.astype(np.uint8),'participant':np.arange(n),'target':np.array(target),'training_events':np.array([20] if isolated else range(10,101,10))}
    if not isolated:
        t,cen=crossing(correct,c); behavioral.update({'restricted_time':t,'censored':cen,'crossing_time':np.where(cen,-1,t)})
    diagnostics={'weights':np.stack(ws,axis=1),'matches':np.stack(ms,axis=1),'activity':np.stack(acts,axis=1),
                 'potentiation':np.stack(pots,axis=1),'depression':np.stack(deps,axis=1),'extra_change':np.stack(extras,axis=1),
                 'probabilities':q,'target_schedule':np.array(schedule),'activation_epsilon':eps}
    return behavioral,diagnostics

BEHAVIOR_FIELDS={'responses','counts','participant','target','training_events','restricted_time','censored','crossing_time'}
def validate_behavior(b):
    if set(b)-BEHAVIOR_FIELDS: raise AssertionError('A0 non-behavioral field in behavioral schema')
    if not np.all(np.isin(b['responses'],[0,1,2])): raise AssertionError('A0 response code')
