"""Review first; exact candidate approval required for a single recovery attempt."""
import argparse,hashlib,importlib.util,json,os,sys
from pathlib import Path
from datetime import datetime,timezone
ROOT=Path(__file__).resolve().parent
SCOPE='recovery_fitting_only_both_modes_maxiter50000_maxfun100000'
def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def read(p):return json.loads(Path(p).read_text())
def check(x,message):
    if not x:raise ValueError(message)
def save(p,x):
    with open(p,'x') as f:json.dump(x,f,indent=2,allow_nan=False);f.write('\n')
def stamp():return datetime.now(timezone.utc).strftime('%Y%m%d_%H%M%S_%f')
def load(name,p):
    s=importlib.util.spec_from_file_location(name,p);m=importlib.util.module_from_spec(s);s.loader.exec_module(m);return m

def package_check():
    for n,h in read(ROOT/'MANIFEST.json').items():check(sha(ROOT/n)==h,'Recovery package changed: '+n)
    text=(ROOT/'reference/evaluation.py').read_text()
    for a,b in read(ROOT/'PATCH_RULES.json'):
        check(text.count(a)==1,'Patch ambiguity');text=text.replace(a,b)
    check(text==(ROOT/'recovery_evaluation.py').read_text(),'Unlisted evaluator change')

def verify(entry,driver,approved,failed):
    package_check()
    check(sha(entry/'entry.py')==sha(ROOT/'reference/entry.py'),'Original entry source')
    check(sha(failed/'F1.json')==sha(ROOT/'reference/F1.json'),'Original F1 identity')
    check(sha(failed/'FAILED.json')==sha(ROOT/'reference/FAILED.json'),'Failed attempt identity')
    check(not (failed/'COMPLETE.json').exists(),'Original attempt unexpectedly complete')
    lock=approved/'F1_FIT_ACTIVE.lock';check(lock.is_file(),'Original retained lock missing')
    original=read(failed/'F1.json');check(sha(entry/'MANIFEST.json')==original['candidate']['entry_manifest_sha256'],'Original entry manifest binding');check(read(lock)['candidate_sha256']==original['candidate_sha256'],'Original lock binding')
    module=load('frozen_recovery_entry',entry/'entry.py');c,run,r=module.verify(driver,approved)
    check(sha(driver/'preparation/release/bispm/evaluation.py')==sha(ROOT/'reference/evaluation.py'),'Frozen evaluator identity')
    check(c['base_draws']==256 and c['repeats']==10 and c['participants']==60 and len(c['models'])==7,'Production scale')
    for k in ['f0_sha256','v1_sha256','attempt_sha256']:check(original['candidate'][k]==r[k],'Original F1 chain '+k)
    contract=dict(kind='F1 numerical recovery candidate',scope=SCOPE,manifest_sha256=sha(ROOT/'MANIFEST.json'),original_f1_sha256=sha(failed/'F1.json'),failed_sha256=sha(failed/'FAILED.json'),retained_lock_sha256=sha(lock),f0_sha256=r['f0_sha256'],v1_sha256=r['v1_sha256'],attempt_sha256=r['attempt_sha256'],modes=['heterogeneous','homogeneous'],primary='heterogeneous',max_iter=50000,maxfun=100000,scientific_generation_authorized=False,stage_B_authorized=False,paths=dict(entry=str(entry),driver=str(driver),approved=str(approved),failed_run=str(failed)))
    return module,c,run,r,contract

def authorization(a,digest):
    check(a.get('approved') is True and a.get('candidate_sha256')==digest and a.get('scope')==SCOPE,'Exact recovery approval required')
    check(isinstance(a.get('operator'),str) and bool(a['operator'].strip()),'Approval operator')

def run_fits(module,c,run,driver,approved,out):
    from optimizer import fit
    evaluator=load('bispm.recovery_evaluation',ROOT/'recovery_evaluation.py')
    modes=iter(['heterogeneous','homogeneous']);completed=[]
    with open(out/'FIT_TELEMETRY.jsonl','x',buffering=1) as log:
        def emit(record):
            record=dict(record,utc=datetime.now(timezone.utc).isoformat());log.write(json.dumps(record,allow_nan=False)+'\n');log.flush()
            if record['event'] in ['fit_start','fit_complete','fit_failed']:print(record['event'],record['context'],flush=True)
        def evaluate(X,y,g,config):
            mode=next(modes)
            evaluator.RECOVERY_FIT=lambda e,x,t,ctx:fit(e,x,t,dict(ctx,mode=mode),emit)
            result=evaluator.evaluate(X,y,g,config);completed.append(mode);return result
        f=read(approved/'F0.json');prov=dict(sha256=f['candidate']['input_sha256'],environment=f['candidate']['required_environment'],producer_id='F0_driver_0_1:'+sha(approved/'F0.json'))
        module._collect_and_fit(out,c,run,read(driver/'evidence/BASE_DRAWS.json'),prov,'instrumented_runtime',evaluate,evaluator.bootstrap)
        check(completed==['heterogeneous','homogeneous'],'Mode coverage')

def execute(candidate,approval,verified,driver,approved):
    module,c,run,r,contract=verified
    check(read(candidate)==contract,'Candidate differs from reviewed inputs');authorization(read(approval),sha(candidate))
    # The original lock is preserved. A separate collection-wide single-use lock
    # prevents retries, concurrent recoveries and copying this package to bypass it.
    lock=approved/'F1_RECOVERY_ACTIVE.lock'
    fd=os.open(lock,os.O_CREAT|os.O_EXCL|os.O_WRONLY)
    out=ROOT/('recovery_fit_'+stamp())
    with os.fdopen(fd,'w') as f:json.dump(dict(candidate_sha256=sha(candidate),pid=os.getpid(),output=str(out),single_use=True),f)
    out.mkdir()
    save(out/'F1.json',dict(kind='approved recovery',candidate=contract,candidate_sha256=sha(candidate),approval=read(approval),issued_utc=datetime.now(timezone.utc).isoformat(),stage_B_authorized=True))
    try:run_fits(module,c,run,driver,approved,out)
    except BaseException as exc:
        save(out/'FAILED.json',dict(error_type=type(exc).__name__,message=str(exc),review_required=True,lock_retained=str(lock),original_lock_preserved=True));raise
    save(out/'RECOVERY_COMPLETE.json',dict(candidate_sha256=sha(candidate),files_sha256={str(p.relative_to(out)):sha(p) for p in sorted(out.rglob('*')) if p.is_file()},no_generation=True,original_attempt_preserved=True,lock_retained_as_single_use_record=True))
    return out

def main():
    p=argparse.ArgumentParser();p.add_argument('command',choices=['review','fit']);p.add_argument('--entry',type=Path,required=True);p.add_argument('--driver',type=Path,required=True);p.add_argument('--approved',type=Path,required=True);p.add_argument('--failed-run',type=Path,required=True);p.add_argument('--candidate',type=Path);p.add_argument('--approval',type=Path);a=p.parse_args()
    paths=[x.resolve() for x in [a.entry,a.driver,a.approved,a.failed_run]]
    verified=verify(*paths)
    if a.command=='review':
        out=ROOT/('review_'+stamp());out.mkdir();save(out/'F1_RECOVERY_CANDIDATE.json',verified[-1]);print('Candidate:',out/'F1_RECOVERY_CANDIDATE.json');print('Candidate SHA-256:',sha(out/'F1_RECOVERY_CANDIDATE.json'));print('No scientific generation or fitting performed.');return
    check(a.candidate is not None and a.approval is not None,'Candidate and approval required')
    print('Completed:',execute(a.candidate,a.approval,verified,paths[1],paths[2]))
if __name__=='__main__':main()
