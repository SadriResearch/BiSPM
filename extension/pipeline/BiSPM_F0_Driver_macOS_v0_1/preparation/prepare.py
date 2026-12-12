"""Metadata only. No model generation, validation study, classifier fit or freeze authorization."""
import argparse,hashlib,json,os,re,sys,tempfile,shutil
from datetime import datetime,timezone
from pathlib import Path
ROOT=Path(__file__).resolve().parent
sys.path.insert(0,str(ROOT/'release'))
import numpy as np
from bispm.provenance import verify,environment
from bispm.evaluation import fold_map
from bispm.rng import base_draws
from bispm.archive_io import plan
from bispm.stress_workflow import plan as stress_plan


def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def read(p):return json.loads(Path(p).read_text())
def dump(p,x):Path(p).write_text(json.dumps(x,indent=2,sort_keys=True,allow_nan=False)+'\n')


def evidence(root):
    v=read(root/'evidence/Mac_0_5_7_RESULT.json');log=(root/'evidence/Mac_0_5_7_tests.txt').read_text();ids=[]
    for method,cls in re.findall(r'^(test_\w+) \(([^)]+)\) \.\.\. ok$',log,re.M):ids.append(cls if cls.endswith('.'+method) else cls+'.'+method)
    if len(ids)!=94 or len(set(ids))!=94 or set(ids)!=set(v['test_ids']) or (v['tests_run'],v['failures'],v['errors'])!=(94,0,0):raise ValueError('Mac evidence mismatch')
    if not re.search(r'Ran 94 tests in [0-9.]+s\s+OK',log):raise ValueError('log summary')
    if v['software_tests_only'] is not True or any(v[k] is not False for k in ('memory_simulations_run','scientific_classifier_fits_run','stage_B_authorized')):raise ValueError('evidence scope')
    for name,h in v['source_sha256'].items():
        p=(root/'release'/name).resolve()
        if not p.is_relative_to((root/'release').resolve()) or sha(p)!=h:raise ValueError('Mac source mismatch')
    return v


def folds(c):
    g=np.arange(c['base_draws']);outer=fold_map(g,c['split_seed'],c['outer_folds']);inner={}
    for f in range(c['outer_folds']):
        train=[int(x) for x in g if outer[int(x)]!=f]
        inner[str(f)]=fold_map(train,c['inner_seed']+f,c['inner_folds'])
    return {'outer':outer,'inner_by_outer':inner,'applies_to':'same canonical groups across classes, repeats, directions and modes; fit modes separately'}


def validate_folds(f,c):
    outer={int(k):v for k,v in f['outer'].items()}
    if set(outer)!=set(range(c['base_draws'])) or set(outer.values())!=set(range(5)):raise ValueError('outer coverage')
    for k,m in f['inner_by_outer'].items():
        training={g for g in outer if outer[g]!=int(k)}
        if {int(g) for g in m}!=training or set(m.values())!=set(range(4)):raise ValueError('inner leakage/coverage')
    if len(f['inner_by_outer'])!=5:raise ValueError('inner fold count')


def prepare(root=ROOT):
    root=Path(root);verify(root/'release');v=evidence(root);c=read(root/'release/config.json')
    if (c['base_draws'],len(c['models']),c['repeats'],c['primary_mode'],c['outer_folds'],c['inner_folds'])!=(256,7,10,'heterogeneous',5,4):raise ValueError('unexpected declared design')
    for key in ('specification','evaluation_annex','accepted_decision','definition_record'):
        if not (root/'release'/c[key]).is_file():raise ValueError('missing governing document')
    contract=read(root/'STAGED_FREEZE_CONTRACT.json');env=environment()
    f=folds(c);validate_folds(f,c);bases=base_draws(c);uniform=plan(c);stress=stress_plan(c)
    if len(uniform)!=35840 or len(stress)!=447:raise ValueError('plan count')
    now=datetime.now(timezone.utc).strftime('%Y%m%d_%H%M%S_%f');dest=root/('freeze_preparation_'+now)
    tmp=Path(tempfile.mkdtemp(prefix='.staging-',dir=root))
    try:
        dump(tmp/'FOLDS.json',f);dump(tmp/'BASE_DRAWS.json',bases)
        dump(tmp/'PLAN.json',dict(primary_mode='heterogeneous',primary_datasets=17920,sensitivity_mode='homogeneous',sensitivity_datasets=17920,total_datasets=35840,both_directions_within_each_dataset=True,uniform_units=uniform,stress_jobs=stress))
        dump(tmp/'ENVIRONMENT.json',env)
        inputs={str(p.relative_to(root)):sha(p) for sub in ('release','evidence','docs') for p in sorted((root/sub).rglob('*')) if p.is_file() and '__pycache__' not in p.parts and '.venv' not in p.parts}
        inputs.update({n:sha(root/n) for n in ('prepare.py','test_prepare.py','run_prepare.sh','STAGED_FREEZE_CONTRACT.json')})
        missing=['scientific runtime coverage','A1-I measured results','A2-M measured results','sampler-control record for authorized run','stress disposition','explicit scientific-run decision','pre-fit release decision','nearest-competitor literature closure']
        status=dict(kind='freeze preparation candidate only',created_utc=datetime.now(timezone.utc).isoformat(),metadata_checks_passed=True,mac_environment_matches_verified=env==v['environment'],scientific_generation_authorized=False,stage_B_authorized=False,scientific_freeze_complete=False,missing=missing,stage_contract=contract)
        dump(tmp/'STATUS.json',status)
        artifacts={p.name:sha(p) for p in sorted(tmp.iterdir())}
        dump(tmp/'STAGING_MANIFEST.json',dict(input_sha256=inputs,artifact_sha256=artifacts,kind='integrity snapshot, not FREEZE.json',stage_B_authorized=False))
        os.rename(tmp,dest)
    except BaseException:shutil.rmtree(tmp,ignore_errors=True);raise
    return dest


def check_snapshot(path,root=ROOT):
    path=Path(path);root=Path(root);m=read(path/'STAGING_MANIFEST.json')
    for mapping,parent in ((m['input_sha256'],root),(m['artifact_sha256'],path)):
        for name,h in mapping.items():
            p=(parent/name).resolve()
            if not p.is_relative_to(parent.resolve()) or sha(p)!=h:raise ValueError('snapshot integrity mismatch')
    c=read(root/'release/config.json');validate_folds(read(path/'FOLDS.json'),c)
    if read(path/'STATUS.json')['stage_B_authorized'] is not False:raise ValueError('preparation cannot authorize fit')
    return True

if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--verify',type=Path);a=p.parse_args()
    if a.verify:check_snapshot(a.verify);print('Preparation snapshot verified; no scientific run authorized.')
    else:
        dest=prepare();check_snapshot(dest);print('Preparation candidate:',dest);print('Scientific generation and Stage B remain blocked.')
