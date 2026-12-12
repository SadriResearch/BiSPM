"""F0-bound generation/validity driver. No fitting command or implicit approval."""
import argparse,hashlib,json,os,sys,tempfile
from datetime import datetime,timezone
from pathlib import Path
ROOT=Path(__file__).resolve().parent
RELEASE=ROOT/'preparation/release'
sys.path.insert(0,str(RELEASE))
import numpy as np
from bispm.provenance import environment,verify
from bispm import archive_io as ar,uniform_runtime as ur,stress_workflow as sw
from bispm.runtime_audit import RuntimeAudit
from bispm.rng import base_draws
from bispm.evaluation import fold_map
from bispm.measurement import calibration


def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def read(p):return json.loads(Path(p).read_text())
def encode(x):return json.dumps(x,sort_keys=True,indent=2,allow_nan=False).encode()+b'\n'
def write_new(p,x):ar._commit(p,encode(x))
def now():return datetime.now(timezone.utc).isoformat()


def inventory(root=ROOT):
    root=Path(root);files=[]
    for sub in ('preparation','evidence','docs'):
        files.extend(p for p in (root/sub).rglob('*') if p.is_file() and '__pycache__' not in p.parts and '.venv' not in p.parts)
    files.extend(root/n for n in ('driver.py','test_driver.py','run_review.sh','DRIVER_CONTRACT.json','README.md'))
    return {str(p.relative_to(root)):sha(p) for p in sorted(files)}


def validate_p0(root=ROOT):
    root=Path(root);m=read(root/'evidence/STAGING_MANIFEST.json')
    for table,parent in ((m['input_sha256'],root/'preparation'),(m['artifact_sha256'],root/'evidence')):
        for n,h in table.items():
            p=(parent/n).resolve()
            if not p.is_relative_to(parent.resolve()) or sha(p)!=h:raise ValueError('P0 content mismatch')
    c=read(root/'preparation/release/config.json');p=read(root/'evidence/PLAN.json');bases=read(root/'evidence/BASE_DRAWS.json')
    if bases!=base_draws(c) or p['uniform_units']!=ar.plan(c) or p['stress_jobs']!=sw.plan(c):raise ValueError('P0 design mismatch')
    f=read(root/'evidence/FOLDS.json');outer=fold_map(np.arange(c['base_draws']),c['split_seed'],5)
    if f['outer']!={str(k):v for k,v in outer.items()}:raise ValueError('P0 outer folds')
    for k in range(5):
        inner=fold_map([g for g in outer if outer[g]!=k],c['inner_seed']+k,4)
        if f['inner_by_outer'][str(k)]!={str(g):v for g,v in inner.items()}:raise ValueError('P0 inner folds')
    return c,bases


def candidate(root=ROOT):
    root=Path(root);verify(root/'preparation/release');validate_p0(root)
    return dict(kind='F0 candidate',created_utc=now(),p0_sha256=sha(root/'evidence/STAGING_MANIFEST.json'),
                input_sha256=inventory(root),required_environment=read(root/'evidence/ENVIRONMENT.json'),
                driver_contract=read(root/'DRIVER_CONTRACT.json'),scientific_generation_authorized=False,stage_B_authorized=False)


def validate_candidate(cand,root=ROOT):
    root=Path(root)
    if cand['kind']!='F0 candidate' or cand['scientific_generation_authorized'] is not False or cand['stage_B_authorized'] is not False:raise ValueError('candidate scope')
    if cand['input_sha256']!=inventory(root) or cand['p0_sha256']!=sha(root/'evidence/STAGING_MANIFEST.json'):raise ValueError('candidate changed')
    if cand['required_environment']!=read(root/'evidence/ENVIRONMENT.json') or cand['driver_contract']!=read(root/'DRIVER_CONTRACT.json'):raise ValueError('candidate contract mismatch')
    validate_p0(root)


def validate_approval(a,candidate_hash):
    if set(a)!={'candidate_sha256','operator','decision_text','scope','approved'}:raise ValueError('approval schema')
    if a['candidate_sha256']!=candidate_hash or a['approved'] is not True or a['scope']!='generation_and_validity_only':raise ValueError('approval scope/hash')
    if not all(isinstance(a[k],str) and a[k].strip() for k in ('operator','decision_text')):raise ValueError('approval identity/text')


def issue_f0(candidate_path,approval_path,out,root=ROOT):
    cand=read(candidate_path);validate_candidate(cand,root);a=read(approval_path);validate_approval(a,sha(candidate_path))
    if environment()!=cand['required_environment']:raise ValueError('F0 requires verified Mac environment')
    f0=dict(kind='F0 generation and validity only',issued_utc=now(),candidate=cand,candidate_sha256=sha(candidate_path),approval=a,
            scientific_generation_authorized=True,stage_B_authorized=False)
    write_new(out,f0);return f0


def validate_f0(f0,root=ROOT):
    if f0['kind']!='F0 generation and validity only' or f0['scientific_generation_authorized'] is not True or f0['stage_B_authorized'] is not False:raise ValueError('F0 scope')
    cand=f0['candidate'];validate_candidate(cand,root)
    if hashlib.sha256(encode(cand)).hexdigest()!=f0['candidate_sha256']:raise ValueError('candidate bytes')
    validate_approval(f0['approval'],f0['candidate_sha256'])
    if environment()!=cand['required_environment']:raise ValueError('runtime environment changed')
    return validate_p0(root)


def uniform_producer(base,c,meta):
    a=RuntimeAudit(c)
    try:payload=a.run(base,meta['model'],meta['base_draw'],meta['repeat'],meta['mode'])
    except BaseException as exc:exc.bispm_runtime_receipt=a.receipt();raise
    print('Completed uniform unit',ar.dataset_key(meta),flush=True)
    return payload,a.receipt()


def stress_producer(c,j):
    out=sw.produce(c,j);print('Completed stress unit',sw.job_key(j),flush=True);return out


def decide(uniform,stress,sampler):
    complete=uniform['complete'] and stress['complete']
    return dict(collections_complete=complete,
                required_runtime_pass=complete and uniform['full_runtime_A0_pass'] is True and stress['full_runtime_A0_pass'] is True,
                sampler_pass=bool(sampler) and all(r['passed'] for r in sampler),stage_B_authorized=False)


def execute(root,c,bases,prov,f0_hash,uniform_budget,stress_budget,*,_uniform=uniform_producer,_stress=stress_producer,_calibration=calibration,evidence_kind='instrumented_runtime'):
    """Internal orchestration. CLI calls only after validate_f0; tests inject doubles."""
    for n in (uniform_budget,stress_budget):
        if type(n) is not int or n<0:raise ValueError('explicit nonnegative budgets required')
    root=Path(root).resolve()
    if any(root.is_relative_to((ROOT/x).resolve()) for x in ('preparation','evidence','docs')):raise ValueError('output overlaps bound inputs')
    root.mkdir(parents=True,exist_ok=True)
    identity=dict(f0_sha256=f0_hash,provenance=prov,evidence_kind=evidence_kind,stage_B_authorized=False)
    ip=root/'RUN_IDENTITY.json'
    if ip.exists():
        if read(ip)!=identity:raise ValueError('run F0/provenance changed')
    else:
        if any(root.iterdir()):raise ValueError('unbound run directory')
        write_new(ip,identity)
    sampler=_calibration(c['control_seed'],c['control_sequences'])
    sp=root/'SAMPLER.json'
    if sp.exists():
        if read(sp)!=sampler:raise ValueError('sampler record mismatch')
    else:write_new(sp,sampler)
    if not sampler or not all(r['passed'] for r in sampler):raise ValueError('sampler controls failed; generation stopped')
    u=ur.run_units(root/'uniform',c,bases,prov,_uniform,evidence_kind=evidence_kind,max_new=uniform_budget)
    stressprov=dict(source_sha256=prov['sha256'],environment=prov['environment'],producer_id=prov['producer_id'])
    s=sw.run(root/'stress',c,stressprov,_stress,max_new=stress_budget)
    state=decide(u,s,sampler);reference=None
    if state['collections_complete']:
        reference=ur.collect_complete(root/'uniform',c,bases,prov,evidence_kind=evidence_kind)
        state.update(A1_I_pass=reference['reference']['A1_I']['passed'],A2_M_pass=True)
        # A2-M consistency is reconstructed by strict saved-data validation, not a crossing-rate bar.
        state['required_validity_pass']=state['required_runtime_pass'] and state['sampler_pass'] and state['A1_I_pass'] and state['A2_M_pass']
    else:state.update(A1_I_pass=None,A2_M_pass=None,required_validity_pass=None)
    state.update(f0_sha256=f0_hash,created_utc=now(),uniform=u,stress=s,reference=reference,
                 evidence_kind=evidence_kind,stage_B_authorized=False,stress_disposition='descriptive flags require review; no additional numerical gate invented')
    name='V1_COMPLETE' if state['collections_complete'] else 'V1_PARTIAL'
    # Each attempt is new, even if a prior complete result exists; no historical overwrite.
    dest=root/(name+'_'+datetime.now(timezone.utc).strftime('%Y%m%d_%H%M%S_%f')+'.json')
    write_new(dest,state)
    files={str(p.relative_to(root)):sha(p) for p in root.rglob('*') if p.is_file() and not p.name.startswith('.pending-') and not p.name.startswith('ATTEMPT_')}
    write_new(root/('ATTEMPT_'+dest.stem+'.json'),dict(f0_sha256=f0_hash,result_sha256=sha(dest),files_sha256=files,stage_B_authorized=False))
    return state


def main():
    p=argparse.ArgumentParser(description=__doc__);sub=p.add_subparsers(dest='command',required=True)
    q=sub.add_parser('candidate');q.add_argument('--out',type=Path,required=True)
    q=sub.add_parser('issue-f0');q.add_argument('--candidate',type=Path,required=True);q.add_argument('--approval',type=Path,required=True);q.add_argument('--out',type=Path,required=True)
    q=sub.add_parser('run-v1');q.add_argument('--f0',type=Path,required=True);q.add_argument('--out',type=Path,required=True);q.add_argument('--uniform-units',type=int,required=True);q.add_argument('--stress-units',type=int,required=True)
    a=p.parse_args()
    if a.command=='candidate':write_new(a.out,candidate());print('Candidate only:',a.out);return
    if a.command=='issue-f0':issue_f0(a.candidate,a.approval,a.out);print('F0 issued; fitting remains blocked.');return
    f=read(a.f0);c,bases=validate_f0(f);prov=dict(sha256=f['candidate']['input_sha256'],environment=environment(),producer_id='F0_driver_0_1:'+sha(a.f0))
    r=execute(a.out,c,bases,prov,sha(a.f0),a.uniform_units,a.stress_units)
    print('V1 state:',{k:r[k] for k in ['collections_complete','required_validity_pass','stage_B_authorized']})
if __name__=='__main__':main()
