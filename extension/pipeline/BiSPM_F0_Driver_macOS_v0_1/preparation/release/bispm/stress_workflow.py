"""Separate stress coverage and durable runtime evidence. No public run enabled."""
from copy import deepcopy
from pathlib import Path
from collections import Counter
import gzip
import numpy as np
from . import legacy_model, protocol
from .runtime_audit import RuntimeAudit, validate_receipt
from .archive_io import dumps, loads, digest, _commit
from .reconciliation import derive_saved_dataset
from .measurement import first_crossing

NAMESPACE = 'BiSPM_stress_0_5_6'


def plan(c):
    jobs=[]
    for mi,model in enumerate(c['models']):
        for vi,category,base in legacy_model.parameter_vectors(c,model,mi,True):
            jobs.append(dict(model=model,vector=vi,category=category,base=base,mode='homogeneous',repeat=0))
    return jobs


def job_key(j):return '{}_{}_{:04d}'.format(j['model'],j['category'],j['vector'])


def validate_job(c,j):
    if not any(j==x for x in plan(c)): raise ValueError('not an exact declared stress job')


def participants(base,c,model,g,repeat,mode):
    if mode!='homogeneous' or repeat!=0: raise ValueError('stress is homogeneous repeat 0')
    return {k:np.full(c['participants'],v) for k,v in base.items()}, []


def identity(c,j):
    return dict(model=j['model'],base_draw=j['vector'],repeat=0,mode='homogeneous',namespace=NAMESPACE,
                config_sha256=digest(dumps(c)),base_sha256=digest(dumps(j['base'])))


def produce(c,j,backend=None):
    validate_job(c,j)
    audit=RuntimeAudit(c,backend)
    try:
        out=audit.run(j['base'],j['model'],j['vector'],0,'homogeneous',namespace=NAMESPACE,participant_factory=participants)
    except BaseException as exc:
        exc.bispm_runtime_receipt=audit.receipt()
        raise
    return out,audit.receipt()


def derive(c,j,payload,receipt):
    validate_job(c,j); validate_receipt(receipt,payload,identity(c,j))
    b,l,h=payload
    if h!=[]: raise ValueError('homogeneous stress has no jitter report')
    for d in 'BC':
        for k,v in j['base'].items():
            if not np.array_equal(l[d]['parameters'][k],np.full(c['participants'],v)):
                raise ValueError('stress limit was clipped or parameters changed')
    # The exact source plan above is authoritative; widen only an explicitly
    # declared limit coordinate in this LOCAL validation view, never learning config.
    view=deepcopy(c)
    for k,v in j['base'].items():
        lo,hi=c['domains'][k]
        if not lo<=v<=hi: view['domains'][k]=[min(lo,v),max(hi,v)]
    view['base_draws']=max(c['base_draws'],j['vector']+1)
    meta=dict(model=j['model'],mode='homogeneous',base_draw=j['vector'],repeat=0)
    result=derive_saved_dataset(b,l,j['base'],view,meta)
    # Only declared descriptive full-phase cells, not a search for a best window.
    flags={}
    for row in result['reference_rows']:
        threshold=c['accuracy_minimum'] if row['metric']=='accuracy' else c['crossing_minimum'] if row['metric']=='crossing' else c['feasible_episode_minimum']
        key=':'.join((row['arm'],row['phase'],row['metric']))
        flags[key]=dict(mean=row['mean'],flagged=bool(row['mean']<threshold),threshold=threshold,rule='below reference; descriptive only')
    for d in 'BC':
        for arm,phases in [('isolated',['isolated']),('naive',['naive']),('relearn',['interference','relearn'])]:
            for metric in ('nonmonotonic_target','both_weights_saturated','sustained_competitor_potentiation'):
                values=np.logical_or.reduce([receipt['train_diagnostics'][d+':'+p][metric] for p in phases])
                flags[arm+'_'+d+':dynamic:'+metric]=dict(mean=float(values.mean()),flagged=bool(values.any()),rule='at least one participant; phase union for this arm only')
            if arm!='isolated':
                correct=b[d][arm][:,:,0]; y,delta=first_crossing(correct)
                values=((correct<17) & (np.arange(10)[None,:]*10+10>y[:,None])).any(1) & (delta==1)
                flags[arm+'_'+d+':dynamic:relapse_all_participants']=dict(mean=float(values.mean()),flagged=bool(values.any()),rule='at least one participant; censored participants contribute false')
    return dict(job=deepcopy(j),runtime=receipt,flags=flags,saved_audit=result['A0_saved'],
                statistical_scope='descriptive stress vectors, not prevalence or bootstrap gate',stage_B_authorized=False)


def coverage(c,jobs,records):
    wanted={job_key(j):j for j in jobs}
    if len(wanted)!=len(jobs): raise ValueError('duplicate planned job')
    seen={}
    for r in records:
        key=job_key(r['job'])
        if key not in wanted or key in seen or r['job']!=wanted[key]:raise ValueError('unexpected/duplicate coverage')
        if r['runtime']['status']!='complete' or r['runtime']['runtime_checks_passed'] is not True:raise ValueError('incomplete runtime record')
        seen[key]=r
    table=[]
    for model,category in sorted({(j['model'],j['category']) for j in jobs}):
        selected=[k for k,j in wanted.items() if (j['model'],j['category'])==(model,category)]
        done=[seen[k] for k in selected if k in seen]
        flagkeys=set.intersection(*(set(r['flags']) for r in done)) if done else set()
        if any(set(r['flags'])!=flagkeys for r in done): raise ValueError('inconsistent stress flag schema')
        table.append(dict(model=model,category=category,planned_vectors=len(selected),completed_vectors=len(done),missing_vectors=len(selected)-len(done),
                          flags={k:dict(flagged_vectors=sum(r['flags'][k]['flagged'] for r in done),tested_vectors=len(done),
                                        fraction=sum(r['flags'][k]['flagged'] for r in done)/len(done)) for k in sorted(flagkeys)}))
    complete=len(seen)==len(wanted) and bool(wanted)
    all_runtime=complete and all(r['runtime']['evidence_kind']=='instrumented_runtime' and r['runtime']['full_runtime_A0_pass'] is True for r in seen.values())
    return dict(complete=complete,planned_vectors=len(wanted),completed_vectors=len(seen),table=table,
                full_runtime_A0_pass=True if all_runtime else None,stage_B_authorized=False,
                interpretation='Per-category descriptive counts; cross-class fractions are not prevalence comparisons. No uniform-domain pooling.')


def write_runtime_evidence(path,c,base,meta,payload,receipt):
    """Generic atomic runtime bundle, also usable for a uniform audited dataset."""
    ident=dict(**meta,config_sha256=digest(dumps(c)),base_sha256=digest(dumps(base)))
    validate_receipt(receipt,payload,ident)
    body=dict(config=c,base=base,identity=ident,payload=list(payload),receipt=receipt)
    data=dumps(body); envelope=dumps(dict(body=body,sha256=digest(data)))
    _commit(path,gzip.compress(envelope,mtime=0))


def read_runtime_evidence(path,c,base,meta):
    envelope=loads(gzip.decompress(Path(path).read_bytes()));body=envelope['body']
    if set(envelope)!={'body','sha256'} or digest(dumps(body))!=envelope['sha256']:raise ValueError('runtime bundle hash')
    ident=dict(**meta,config_sha256=digest(dumps(c)),base_sha256=digest(dumps(base)))
    if body['identity']!=ident or dumps(body['config'])!=dumps(c) or dumps(body['base'])!=dumps(base):raise ValueError('runtime bundle identity')
    validate_receipt(body['receipt'],body['payload'],ident)
    return body['payload'],body['receipt']


def run(root,c,provenance,producer=None,max_new=None):
    """Internal coordinator; tests explicitly inject fabricated producers.

Complete runs return descriptive stress coverage only. Missing/corrupt units
never yield a full A0 pass. Source/environment binding must come from the future
verified release; this identity file is not FREEZE.json.
"""
    root=Path(root);jobs=plan(c)
    if not provenance or set(provenance)!={'source_sha256','environment','producer_id'}:raise ValueError('provenance schema')
    if not provenance['environment'] or not provenance['producer_id'] or not provenance['source_sha256']:raise ValueError('empty provenance')
    for h in provenance['source_sha256'].values():
        if type(h) is not str or len(h)!=64 or any(x not in '0123456789abcdef' for x in h):raise ValueError('source hash')
    ident=dumps(dict(config=c,jobs=jobs,provenance=provenance,namespace=NAMESPACE,stage_B_authorized=False))
    root.mkdir(parents=True,exist_ok=True);ip=root/'STRESS_IDENTITY.json'
    if ip.exists():
        if ip.read_bytes()!=ident:raise ValueError('stress resume identity changed')
    else:
        if any(root.iterdir()):raise ValueError('unbound stress directory')
        _commit(ip,ident)
    folder=root/'units';folder.mkdir(exist_ok=True)
    expected={job_key(j)+'.json.gz' for j in jobs}
    if any(p.name not in expected and not p.name.startswith('.pending-') for p in folder.iterdir()):raise ValueError('unexpected stress unit')
    if max_new is not None and (type(max_new) is not int or max_new<0):raise ValueError('max_new')
    records=[];made=0;reused=0
    for j in jobs:
        p=folder/(job_key(j)+'.json.gz')
        meta={k:v for k,v in identity(c,j).items() if k not in ('config_sha256','base_sha256')}
        if p.exists():
            payload,receipt=read_runtime_evidence(p,c,j['base'],meta);reused+=1
        else:
            if max_new is not None and made>=max_new:continue
            try:
                payload,receipt=(producer or produce)(c,j)
                derive(c,j,payload,receipt)  # No publication if runtime or saved checks fail.
                write_runtime_evidence(p,c,j['base'],meta,payload,receipt);made+=1
            except BaseException as exc:
                from uuid import uuid4
                failed=dict(job=j,status='failed',full_runtime_A0_pass=False,stage_B_authorized=False,
                            error=type(exc).__name__,runtime=getattr(exc,'bispm_runtime_receipt',None))
                _commit(root/('FAILURE_'+job_key(j)+'_'+uuid4().hex+'.json'),dumps(failed))
                raise
        records.append(derive(c,j,payload,receipt))
    report=coverage(c,jobs,records);report.update(created=made,reused=reused,recorded_failure_attempts=len(list(root.glob('FAILURE_*.json'))))
    return report
