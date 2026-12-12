"""Private runtime instrumentation of the preserved protocol and dynamics.

No module globals are mutated; no import-time work or public scientific entry
point is enabled. Test backends are explicitly marked fabricated in receipts.
"""
from copy import deepcopy
from types import FunctionType, SimpleNamespace
import numpy as np
from . import protocol, measurement, legacy_model
from .archive_io import dumps, digest


def clone(fn, **overrides):
    space = dict(fn.__globals__); space.update(overrides)
    f = FunctionType(fn.__code__, space, fn.__name__, fn.__defaults__, fn.__closure__)
    f.__kwdefaults__ = fn.__kwdefaults__
    return f


def schedule():
    rows = []
    def add(kind, d, phase, target, events=None, ticks=None):
        rows.append(dict(kind=kind, direction=d, phase=phase, target=target, events=events, ticks=ticks))
    for target, d in enumerate('BC'):
        for phase, t, count in [('first',target,20), ('interference',1-target,20)]:
            for _ in range(count): add('train',d,phase,t)
        add('read',d,'immediate',target,40,0)
        for phase in ('none','similar','dissimilar'):
            for _ in range(12): add('retention',d,phase,target)
            add('read',d,phase,target,40,12)
        add('read',d,'suppressed',target,40,12)
        for phase, count, offset in [('relearn',100,40),('naive',100,0),('isolated',20,0)]:
            for j in range(count):
                add('train',d,phase,target)
                if phase != 'isolated' and (j+1)%10 == 0: add('read',d,phase,target,offset+j+1,0)
        add('read',d,'isolated_endpoint',target,20,0)
    return rows


class _Numpy:
    def __init__(self, clip): self.clip = clip
    def __getattr__(self, name): return getattr(np, name)


class RuntimeAudit:
    def __init__(self, c, backend=None):
        self.c = deepcopy(c); self.backend = backend or legacy_model
        self.fixture = backend is not None
        self.expected = schedule(); self.index = 0; self.cells = {}; self.current = None
        self.counts = dict(bounded=0, activity_clip=0, plasticity=0, probabilities=0, categorical=0)
        self.preclip_excursions = 0; self.status = 'not_started'; self.error = None
        self.identity = None; self.payload_hash = None; self.dynamics = {}
        fixed = dict(acquisition_events=20, horizon=100, events_per_block=10, responses_per_block=20,
                     correct_per_block=17, consecutive_blocks=2, retention_ticks=12)
        if any(c[k] != v for k,v in fixed.items()): raise ValueError('unsupported schedule')

    def _finite(self, a, shape=None):
        a = np.asarray(a)
        if a.dtype.kind not in 'fiu' or (shape is not None and a.shape != shape) or not np.isfinite(a).all():
            raise ValueError('runtime finite/shape check')
        return a

    def _bounded(self, a, shape=None):
        a = self._finite(a, shape); tol = self.c['bounds_tolerance']
        if np.any((a < -tol) | (a > 1+tol)): raise ValueError('runtime bounded state/activity')
        return a

    def bounded(self, a, c, name='state'):
        self._bounded(a); self.counts['bounded'] += 1
        return legacy_model.bounded(a,c,name)

    def clip(self, raw, lo, hi):
        if lo != 0 or hi != 1: raise ValueError('unexpected activity clipping')
        a = self._finite(raw); self.preclip_excursions += int(((a<0)|(a>1)).sum())
        self.counts['activity_clip'] += 1
        return np.clip(a,lo,hi)  # Expected finite excursions are not failures.

    def plasticity(self,w,a,x,p,model):
        self._bounded(w); self._bounded(a); self._finite(x)
        out = self.backend.plasticity(w,a,x,p,model)
        if len(out) != 3: raise ValueError('plasticity schema')
        v,po,de = out; self._bounded(v)
        for inc in (po,de):
            if np.any(self._finite(inc)<0): raise ValueError('negative plasticity increment')
        if not np.allclose(v,w+po-de,atol=self.c['bounds_tolerance'],rtol=0): raise ValueError('plasticity arithmetic')
        self.counts['plasticity'] += 1
        return out

    def _enter(self,kind,target):
        if self.current is not None or self.index >= len(self.expected): raise ValueError('unexpected runtime event')
        e = self.expected[self.index]
        if (kind,target) != (e['kind'],e['target']): raise ValueError('runtime order or target')
        self.current = e
        return e

    def _leave(self):
        e=self.current; key=':'.join((e['direction'],e['phase'],e['kind']))
        self.cells[key]=self.cells.get(key,0)+1; self.index+=1; self.current=None

    def _parameters(self,p):
        if set(p)!=set(self.c['domains']): raise ValueError('parameter schema')
        for a in p.values(): self._finite(a,(self.c['participants'],))
        if np.any(p['theta_d']>=p['theta_p']): raise ValueError('threshold order')

    def _train(self, fn, w,m,t,p,model,eps,c):
        self._enter('train',t); n=c['participants']; self._parameters(p)
        self._finite(eps,(n,)); self._bounded(w,(n,2)); self._bounded(m,(n,2))
        before=deepcopy((w,m)); old=dict(self.counts)
        out=fn(w,m,t,p,model,eps,c)
        if len(out)!=6: raise ValueError('training output')
        wn,mn,a,po,de,ex=out
        for v in (wn,mn,a): self._bounded(v,(n,2))
        for v in (po,de,ex): self._finite(v,(n,2))
        if np.any(po<0) or np.any(de<0): raise ValueError('negative increment')
        if not np.allclose(wn,before[0]+po-de+ex,atol=c['bounds_tolerance'],rtol=0): raise ValueError('weight reconciliation')
        if not np.array_equal(w,before[0]) or not np.array_equal(m,before[1]): raise ValueError('input state mutated')
        for k,v in [('bounded',5),('plasticity',2),('activity_clip',1)]:
            if self.counts[k]-old[k]!=v: raise ValueError('missing internal training checks')
        key=self.current['direction']+':'+self.current['phase']
        if key not in self.dynamics:
            self.dynamics[key]=dict(events=0,positive=np.zeros(n,bool),negative=np.zeros(n,bool),
                                    saturated=np.zeros(n,bool),above=np.zeros(n,int))
        d=self.dynamics[key]; d['events']+=1; delta=wn[:,t]-before[0][:,t]
        d['positive'] |= delta>c['bounds_tolerance']; d['negative'] |= delta < -c['bounds_tolerance']
        d['saturated'] |= ((before[0]>=1-c['descriptive_saturation_epsilon']).all(1) |
                           (wn>=1-c['descriptive_saturation_epsilon']).all(1))
        d['above'] += (a[:,1-t]>=p['theta_p']).astype(int)
        self._leave(); return out

    def _retention(self,fn,w,m,p,model,x,eps,u,bg,c,original=0):
        e=self._enter('retention',original); n=c['participants']; self._parameters(p)
        want={'none':0,'similar':c['similar_input'],'dissimilar':c['dissimilar_input']}[e['phase']]
        if x!=want: raise ValueError('retention condition')
        self._finite(eps,(n,)); self._finite(bg,(n,2)); self._bounded(u,(n,))
        self._bounded(w,(n,2)); self._bounded(m,(n,2)); before=deepcopy((w,m)); old=dict(self.counts)
        out=fn(w,m,p,model,x,eps,u,bg,c,original=original)
        for v in out: self._bounded(v,(n,2))
        if len(out)!=2: raise ValueError('retention output')
        if not np.array_equal(w,before[0]) or not np.array_equal(m,before[1]): raise ValueError('retention input mutation')
        plastic=int(x>0)+2*int(model=='M3b')
        for k,v in [('bounded',5),('plasticity',plastic),('activity_clip',plastic)]:
            if self.counts[k]-old[k]!=v: raise ValueError('missing internal retention checks')
        self._leave(); return out

    def probabilities(self,w,m,noise,c,suppress=None):
        n=c['participants']; self._bounded(w,(n,2)); self._bounded(m,(n,2)); self._finite(noise,(n,20,2))
        expected=1-self.current['target'] if self.current['phase']=='suppressed' else None
        if suppress!=expected: raise ValueError('suppression identity')
        q=self.backend.probabilities(w,m,noise,c,suppress=suppress); self._bounded(q,(n,20,3))
        if not np.allclose(q.sum(-1),1,atol=1e-12,rtol=0): raise ValueError('probability normalization')
        self.counts['probabilities']+=1
        return q

    def categorical(self,q,u):
        self._bounded(q,(self.c['participants'],20,3)); self._bounded(u,(self.c['participants'],20))
        y=self.backend.categorical(q,u)
        if np.asarray(y).shape!=u.shape or np.asarray(y).dtype.kind not in 'iu' or not np.isin(y,[0,1,2]).all(): raise ValueError('response codes')
        self.counts['categorical']+=1; return y

    def _read(self,fn,state,c,noise,category,target,suppressed=False):
        e=self._enter('read',target); before=deepcopy(state); old=dict(self.counts)
        if bool(suppressed)!=(e['phase']=='suppressed'): raise ValueError('suppression flag')
        if state['events']!=e['events'] or state['ticks']!=e['ticks']: raise ValueError('readout chronology')
        for k in ('weights','matches'): self._bounded(state[k],(c['participants'],2))
        out=fn(state,c,noise,category,target,suppressed)
        measurement.equal_state(before,state); measurement.check_counts(out,(c['participants'],3))
        if any(self.counts[k]-old[k]!=1 for k in ('probabilities','categorical')): raise ValueError('missing readout checks')
        self._leave(); return out

    def run(self,base,model,g,repeat,mode,namespace=None,participant_factory=None,_driver=None):
        if self.status!='not_started': raise ValueError('audit is single use')
        if model not in self.c['models']: raise ValueError('model')
        self.identity=dict(model=model,base_draw=g,repeat=repeat,mode=mode,namespace=namespace,
                           config_sha256=digest(dumps(self.c)),base_sha256=digest(dumps(base)))
        self.fixture = self.fixture or _driver is not None
        self.status='running'
        try:
            ops=dict(np=_Numpy(self.clip),bounded=self.bounded,plasticity=self.plasticity)
            train=clone(self.backend.train,**ops);ret=clone(self.backend.retention_tick,**ops)
            core=SimpleNamespace(train=lambda *a,**k:self._train(train,*a,**k),retention_tick=lambda *a,**k:self._retention(ret,*a,**k))
            reader=clone(measurement.sample_block,legacy=SimpleNamespace(probabilities=self.probabilities,categorical=self.categorical))
            def read(*a,**k): return self._read(reader,*a,**k)
            def streams(seed,*keys): return protocol.stream(seed,*keys) if namespace is None else protocol.stream(seed,namespace,*keys)
            driver=clone(_driver or protocol.generate_dataset,mo=core,sample_block=read,stream=streams,
                         participants=participant_factory or protocol.participants)
            out=driver(base,self.c,model,g,repeat,mode)
            if self.index!=len(self.expected) or self.current is not None: raise ValueError('incomplete runtime schedule')
            if len(out)!=3 or set(out[0])!=set('BC') or set(out[1])!=set('BC'): raise ValueError('protocol return schema')
            # Validate all exposed count arrays as well as the per-call checks.
            measurement.check_counts(out[1]['B']['isolated_counts'],(self.c['participants'],3))
            measurement.check_counts(out[1]['C']['isolated_counts'],(self.c['participants'],3))
            for d in 'BC':
                if set(out[0][d])!={'endpoints','naive','relearn'}: raise ValueError('behavioral whitelist')
                for k,blocks in [('endpoints',5),('naive',10),('relearn',10)]: measurement.check_counts(out[0][d][k],(self.c['participants'],blocks,3))
            self.payload_hash=digest(dumps(list(out))); self.status='complete'
            return out
        except BaseException as exc:
            self.status='failed'; self.error=type(exc).__name__; raise

    def receipt(self):
        complete=self.status=='complete'
        return dict(status=self.status,evidence_kind='fabricated_fixture' if self.fixture else 'instrumented_runtime',
                    runtime_checks_passed=complete,full_runtime_A0_pass=(complete if not self.fixture else None),
                    stage_B_authorized=False,expected_operations=len(self.expected),completed_operations=self.index,
                    counts=dict(self.counts),phase_counts=dict(self.cells),preclip_excursions=self.preclip_excursions,
                    identity=deepcopy(self.identity),payload_sha256=self.payload_hash,error=self.error,
                    train_diagnostics={k:dict(events=v['events'],
                        nonmonotonic_target=(v['positive'] & v['negative']).tolist(),
                        both_weights_saturated=v['saturated'].tolist(),
                        sustained_competitor_potentiation=(v['above']/v['events']>=self.c['descriptive_sustained_potentiation_fraction']).tolist())
                        for k,v in self.dynamics.items()})


def validate_receipt(receipt,payload,identity):
    if receipt['status']!='complete' or receipt['runtime_checks_passed'] is not True or receipt['identity']!=identity:
        raise ValueError('incomplete or mismatched runtime receipt')
    expected_cells={}
    for e in schedule():
        key=':'.join((e['direction'],e['phase'],e['kind']))
        expected_cells[key]=expected_cells.get(key,0)+1
    m=identity['model']; expected_counts=dict(bounded=2960,activity_clip=712 if m=='M3b' else 568,
                                              plasticity=1232 if m=='M3b' else 1088,probabilities=52,categorical=52)
    if receipt['phase_counts']!=expected_cells or receipt['counts']!=expected_counts:
        raise ValueError('runtime receipt check coverage')
    if receipt['evidence_kind'] not in ('fabricated_fixture','instrumented_runtime'):
        raise ValueError('evidence kind')
    if receipt['full_runtime_A0_pass'] is not (None if receipt['evidence_kind']=='fabricated_fixture' else True):
        raise ValueError('runtime claim scope')
    if receipt['completed_operations']!=644 or receipt['expected_operations']!=644: raise ValueError('runtime coverage')
    want={d+':'+phase:count for d in 'BC' for phase,count in [('first',20),('interference',20),('relearn',100),('naive',100),('isolated',20)]}
    if set(receipt['train_diagnostics'])!=set(want): raise ValueError('runtime dynamic coverage')
    n=payload[0]['B']['endpoints'].shape[0]
    for k,count in want.items():
        v=receipt['train_diagnostics'][k]
        if v['events']!=count: raise ValueError('runtime dynamic events')
        for field in ('nonmonotonic_target','both_weights_saturated','sustained_competitor_potentiation'):
            if len(v[field])!=n or any(type(x) is not bool for x in v[field]): raise ValueError('runtime diagnostic flags')
    if receipt['payload_sha256']!=digest(dumps(list(payload))): raise ValueError('receipt payload binding')
    if receipt['stage_B_authorized'] is not False: raise ValueError('receipt cannot authorize Stage B')
    return True
