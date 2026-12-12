"""Indexed latent diagnostics and descriptive fractional regions, contract 0.5.4.

No feature construction, fitting, gate selection, simulations, or data exclusions.
"""
from copy import deepcopy
import numpy as np
from .diagnostics import fixed_windows
from .evaluation import row_loss

MODELS=('M1','M2','M3','M3b','M4','M5','M6')
LTD={'M3','M3b','M4'}
WINDOWS={'interference':('interference',1,20),'relearn_full':('relearn',1,100),
         **{f'relearn_{s}_{s+19}':('relearn',s,s+19) for s in range(1,100,20)}}

def parameter_flag(model,p):
    if model not in MODELS:raise ValueError('model')
    field,cut,side={'M2':('decay',.005,'lt'),'M4':('decay',.005,'lt'),
                    'M3b':('pbg',.05,'lt'),'M5':('capacity',1.55,'gt'),
                    'M6':('phi',.05,'lt')}.get(model,(None,None,None))
    if field is None:return False
    v=np.asarray(p[field],float)
    if not np.isfinite(v).all():raise ValueError('parameter')
    result=v<cut if side=='lt' else v>cut
    return bool(result) if result.ndim==0 else result

def predicates(model,p,r):
    n=r['events'];occ=r['ltd_interval_occupancy'];above=r['potentiation_occupancy']
    dw=r['net_competitor_change'];actual=r['actual_ltd_updates']
    if type(n) is not int or n<=0 or type(actual) is not int or not 0<=actual<=n:raise ValueError('event count')
    if not all(np.isfinite(x) for x in (occ,above,dw)) or not (0<=occ<=1 and 0<=above<=1) or occ+above>1+1e-12:raise ValueError('window values')
    bits={'occupancy_at_least_minimum':bool(occ>=.05),'potentiation_at_most_maximum':bool(above<=.5),
          'net_negative':bool(dw<0),'actual_ltd_present':actual>0}
    P=parameter_flag(model,p);app=model in LTD;B=bool(occ<.05 or dw>=0) if app else None
    return dict(P=bool(P),B=B,B_applicable=app,U=bool(P or (B if app else False)),
                S=all(bits.values()),predicates=bits)

def _parameters(p,c,n):
    if set(p)!=set(c['domains']):raise ValueError('parameter schema')
    for k,(lo,hi) in c['domains'].items():
        a=np.asarray(p[k])
        if a.shape!=(n,) or not np.isfinite(a).all() or np.any((a<lo)|(a>hi)):raise ValueError('parameter bounds')
    if np.any(np.asarray(p['theta_d'])>=np.asarray(p['theta_p'])):raise ValueError('threshold order')

def _trace(trace,n,events,tol):
    if len(trace)!=events:raise ValueError('missing required window')
    previous=None
    for t in trace:
        for name in ('activity','potentiation','depression'):
            a=np.asarray(t[name])
            if a.shape!=(n,2) or not np.isfinite(a).all() or np.any(a<0) or (name=='activity' and np.any(a>1)):raise ValueError('invalid activity or increment')
        for side in ('before','after'):
            for field in ('weights','matches'):
                a=np.asarray(t[side][field])
                if a.shape!=(n,2) or not np.isfinite(a).all() or np.any((a< -tol)|(a>1+tol)):raise ValueError('invalid bounded state')
        if previous is not None:
            for field in ('weights','matches'):
                if not np.array_equal(previous[field],t['before'][field]):raise ValueError('discontinuous trace')
        previous=t['after']

def indexed_dataset(latent,base,c,meta):
    """Return 14 indexed records with participant predicates; input is read-only.

Metadata identify exactly one dataset. No aggregation across windows/directions.
"""
    if set(meta)!={'model','mode','base_draw','repeat'}:raise ValueError('metadata')
    if meta['model'] not in MODELS or meta['mode'] not in ('homogeneous','heterogeneous'):raise ValueError('metadata value')
    for key,limit in [('base_draw',c['base_draws']),('repeat',c['repeats'])]:
        if type(meta[key]) is not int or not 0<=meta[key]<limit:raise ValueError('metadata index')
    if set(latent)!=set('BC'):raise ValueError('missing direction')
    n=c['participants'];_parameters({k:np.full(n,v) for k,v in base.items()},c,n)
    result=[]
    for d in 'BC':
        l=latent[d];p=l['parameters'];_parameters(p,c,n)
        for k in p:
            if not np.array_equal(p[k],latent['B']['parameters'][k]):raise ValueError('unshared participant parameters')
        _trace(l['interference'],n,20,c['bounds_tolerance']);_trace(l['relearn'],n,100,c['bounds_tolerance'])
        for field in ('weights','matches'):
            if not np.array_equal(l['interference'][-1]['after'][field],l['relearn'][0]['before'][field]):raise ValueError('relearning checkpoint mismatch')
        target='BC'.index(d)
        for label,diagnostics in fixed_windows(l,target).items():
            phase,start,end=WINDOWS[label];phase_target=1-target if phase=='interference' else target
            records=[]
            for i,r in enumerate(diagnostics):
                pi={k:float(v[i]) for k,v in p.items()}
                records.append({**deepcopy(r),**predicates(meta['model'],pi,r)})
            numerators={flag:sum(int(r[flag]) for r in records) if flag!='B' or meta['model'] in LTD else None for flag in ('P','B','U','S')}
            result.append({**meta,'direction':d,'window':label,'phase':phase,'start_event':start,'end_event':end,
                           'target':'BC'[phase_target],'competitor':'BC'[1-phase_target],
                           'denominator':n,'numerators':numerators,'B_applicable':meta['model'] in LTD,
                           **{'q'+flag:(v/n if v is not None else None) for flag,v in numerators.items()},
                           'base_parameter_flag':parameter_flag(meta['model'],base),'participants':records})
    return result

def vector_fractions(records,c):
    """Average ten repeat fractions per indexed slice, no binary vector label."""
    buckets={};coverage={}
    for r in records:
        if r['model'] not in MODELS or r['mode'] not in ('homogeneous','heterogeneous') or r['direction'] not in 'BC' or r['window'] not in WINDOWS:raise ValueError('indexed metadata')
        if type(r['base_draw']) is not int or not 0<=r['base_draw']<c['base_draws'] or type(r['repeat']) is not int or not 0<=r['repeat']<c['repeats']:raise ValueError('indexed ID')
        dataset=tuple(r[k] for k in ('model','mode','base_draw','repeat'))
        seen=coverage.setdefault(dataset,set());index=(r['direction'],r['window'])
        if index in seen:raise ValueError('duplicate window')
        seen.add(index)
        for f in ('P','B','U','S'):
            num=r['numerators'][f];q=r['q'+f]
            if f=='B' and r['model'] not in LTD:
                if num is not None or q is not None:raise ValueError('B applicability')
            elif type(num) is not int or not 0<=num<=c['participants'] or q is None or not np.isfinite(q) or abs(q-num/c['participants'])>1e-12:raise ValueError('fraction mismatch')
        key=tuple(r[k] for k in ('model','mode','base_draw','direction','window'))
        slot=buckets.setdefault(key,{})
        if r['repeat'] in slot or r['denominator']!=c['participants']:raise ValueError('duplicate or wrong denominator')
        slot[r['repeat']]=r
    if any(v!={(d,w) for d in 'BC' for w in WINDOWS} for v in coverage.values()):raise ValueError('missing indexed window')
    if not coverage:raise ValueError('empty indexed archive')
    out=[]
    for key,slot in sorted(buckets.items()):
        if set(slot)!=set(range(c['repeats'])):raise ValueError('incomplete repeat set')
        row=dict(zip(('model','mode','base_draw','direction','window'),key));row['repeats']=c['repeats']
        for f in ('P','B','U','S'):
            values=[slot[j]['q'+f] for j in range(c['repeats'])]
            if any(v is None for v in values):
                if f!='B' or not all(v is None for v in values):raise ValueError('inconsistent applicability')
                row['q'+f]=None
            else:
                if not all(np.isfinite(v) and 0<=v<=1 for v in values):raise ValueError('invalid fraction')
                row['q'+f]=float(np.mean(values))
        out.append(row)
    return out

def _interval(v):
    v=np.asarray(v);valid=np.isfinite(v);n=int(valid.sum())
    return dict(interval=np.quantile(v[valid],[.025,.975]).tolist() if n else None,
                defined_draws=n,undefined_fraction=float((~valid).mean()),conditional_on_defined=True)

def fractional_report(rows,pred,c,flag='U',contrasts=()):
    """One mode/window/direction; predictions keyed by (model,base_draw,repeat).

Every available classifier must have the same full row-key set. There is no fit.
Rows may contain a subset of model classes; output never invents missing classes.
"""
    if flag not in ('P','B','U') or not rows or not pred:raise ValueError('region input')
    slices={tuple(r[k] for k in ('mode','direction','window')) for r in rows}
    if len(slices)!=1:raise ValueError('one indexed slice required')
    index={}
    for r in rows:
        key=(r['model'],r['base_draw'],r['repeat'])
        if key in index or r['model'] not in MODELS:raise ValueError('duplicate or unknown model')
        if type(r['base_draw']) is not int or not 0<=r['base_draw']<c['base_draws'] or type(r['repeat']) is not int or not 0<=r['repeat']<c['repeats']:raise ValueError('row IDs')
        n=r['denominator'];num=r['numerators'][flag];v=r['q'+flag]
        if n!=c['participants']:raise ValueError('participant denominator')
        applicable=flag!='B' or r['model'] in LTD
        if applicable:
            if type(num) is not int or not 0<=num<=n or v is None or not np.isfinite(v) or abs(v-num/n)>1e-12:raise ValueError('fraction numerator mismatch')
        elif v is not None or num is not None:raise ValueError('B applicability')
        index[key]=r
    keys=sorted(index);classes=sorted({k[0] for k in keys});groups=sorted({k[1] for k in keys})
    if set(keys)!={(m,g,r) for m in classes for g in groups for r in range(c['repeats'])}:raise ValueError('incomplete group class repeat layout')
    for values in pred.values():
        if set(values)!=set(keys):raise ValueError('prediction key mismatch')
    y=np.array([MODELS.index(k[0]) for k in keys]);g=np.array([k[1] for k in keys])
    losses={name:row_loss(y,np.array([values[k] for k in keys])) for name,values in pred.items()}
    for a,b in contrasts:
        if a not in losses or b not in losses:raise ValueError('unknown contrast')
    q=np.array([index[k]['q'+flag] if index[k]['q'+flag] is not None else 0 for k in keys])
    app=np.array([flag!='B' or k[0] in LTD for k in keys])
    # Exactly the annex draw order for the sorted available canonical groups.
    draw=np.random.default_rng(c['bootstrap_seed']).integers(0,len(groups),(c['bootstrap_resamples'],len(groups)))
    masks={'all_available':np.ones(len(keys),bool),**{m:y==j for j,m in enumerate(MODELS)}}
    output={}
    for part,w in [('flag',q*app),('complement',(1-q)*app)]:
        output[part]={}
        for label,mask in masks.items():
            weights=w*mask;den=float(weights.sum());positive=weights>0
            groupden=np.array([weights[g==v].sum() for v in groups]);drawden=groupden[draw].sum(1)
            point={};samples={};intervals={}
            for name,loss in losses.items():
                point[name]=float(np.dot(weights,loss)/den) if den>0 else None
                gn=np.array([np.dot(weights[g==v],loss[g==v]) for v in groups]);dn=gn[draw].sum(1)
                samples[name]=np.divide(dn,drawden,out=np.full(len(drawden),np.nan),where=drawden>0)
                intervals[name]=_interval(samples[name])
            output[part][label]=dict(total_datasets=int(mask.sum()),total_participants=int(mask.sum())*c['participants'],
                applicable_datasets=int((mask&app).sum()),positive_weight_datasets=int(positive.sum()),
                contributing_base_groups=int(len(np.unique(g[positive]))),sum_weights=den,
                participant_count=float(den*c['participants']),class_composition={m:dict(positive_datasets=int((positive&(y==j)).sum()),weight=float(weights[y==j].sum())) for j,m in enumerate(MODELS)},
                losses=point,intervals=intervals,
                contrasts={a+' minus '+b:dict(point=(point[a]-point[b]) if den>0 else None,**_interval(samples[a]-samples[b])) for a,b in contrasts})
        output[part]['equal_class_loss']={name:float(np.mean([output[part][m]['losses'][name] for m in MODELS])) if all(output[part][m]['sum_weights']>0 for m in MODELS) else None for name in losses}
    return dict(flag=flag,index=dict(zip(('mode','direction','window'),next(iter(slices)))),parts=output,
                loss_interpretation='dataset loss weighted by participant composition; not participant recovery',
                composition_weighted_not_class_balanced=True,conditional_on_fitted_predictions=True,
                bootstrap_resamples=c['bootstrap_resamples'],stage_B_authorized=False)
