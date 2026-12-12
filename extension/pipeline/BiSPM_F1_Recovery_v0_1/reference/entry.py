"""F1 entry candidate: default review only. Scientific fitting requires bound approval."""
import argparse,hashlib,json,sys,os,importlib.util
from pathlib import Path
from datetime import datetime,timezone
ROOT=Path(__file__).resolve().parent
VNAME='V1_COMPLETE_20261004_223034_617397.json'
def sha(p):
 h=hashlib.sha256()
 with open(p,'rb') as f:
  for b in iter(lambda:f.read(1048576),b''):h.update(b)
 return h.hexdigest()
def read(p):return json.loads(Path(p).read_text())
def check(x,msg):
 if not x:raise ValueError(msg)
def save(p,x):
 with open(p,'x') as f:json.dump(x,f,indent=2,allow_nan=False);f.write('\n')
def stamp():return datetime.now(timezone.utc).strftime('%Y%m%d_%H%M%S_%f')
def validate_bound_f0(driver,f0):
 # Reuse the frozen validator, including scope, nested approval, P0 and platform.
 spec=importlib.util.spec_from_file_location('bispm_frozen_driver_validation',driver/'driver.py')
 module=importlib.util.module_from_spec(spec);spec.loader.exec_module(module)
 return module.validate_f0(f0,driver)

def verify(driver,approved):
 for n,h in read(ROOT/'MANIFEST.json').items():check(sha(ROOT/n)==h,'Entry package mismatch: '+n)
 r=read(ROOT/'evidence/F1_REVIEW.json');candidate=read(ROOT/'evidence/F0_CANDIDATE.json')
 for n,h in r['frozen_input_sha256'].items():check(sha(driver/n)==h,'Frozen source mismatch: '+n)
 check(r['frozen_input_sha256']==candidate['input_sha256'],'Input map')
 check(sha(approved/'F0.json')==r['f0_sha256'],'F0')
 bound_config,bound_bases=validate_bound_f0(driver,read(approved/'F0.json'))
 run=approved/'V1_run';check(sha(run/VNAME)==r['v1_sha256'],'V1');check(sha(run/('ATTEMPT_'+VNAME))==r['attempt_sha256'],'Attempt')
 v=read(run/VNAME)
 for k in ['collections_complete','required_validity_pass','required_runtime_pass','sampler_pass','A1_I_pass','A2_M_pass']:check(v[k] is True,k)
 release=driver/'preparation/release';sys.path.insert(0,str(release))
 from bispm.provenance import environment
 check(environment()==candidate['required_environment'],'Reference environment')
 from bispm.evaluation import fold_map
 import numpy as np
 c=read(release/'config.json');folds=read(driver/'evidence/FOLDS.json');outer=fold_map(np.arange(c['base_draws']),c['split_seed'],5)
 check(folds['outer']=={str(k):v for k,v in outer.items()},'Outer folds')
 for k in range(5):check(folds['inner_by_outer'][str(k)]=={str(g):v for g,v in fold_map([g for g in outer if outer[g]!=k],c['inner_seed']+k,4).items()},'Inner folds')
 check(c==bound_config and read(driver/'evidence/BASE_DRAWS.json')==bound_bases,'F0 design reconciliation')
 return c,run,r

def authorization(a,candidate_digest):
 check(a.get('candidate_sha256')==candidate_digest and a.get('approved') is True and a.get('scope')=='fitting_only_frozen_v05_both_modes','No valid fitting approval')
 check(isinstance(a.get('operator'),str) and bool(a['operator'].strip()),'Approval operator')

def fit_mode(X,y,groups,c,evaluate,bootstrap):
 # Dependency injection supports fabricated routing tests without scientific fits.
 predictions,audit,folds=evaluate(X,y,groups,c)
 return predictions,audit,folds,bootstrap(y,predictions,groups,c)

def _collect_and_fit(out,c,run,bases,prov,evidence_kind,evaluate,bootstrap):
 """Shared entry workflow. Tests supply fabricated archives and evaluator only.
 Production wrapper fixes the evidence kind and frozen evaluator; no CLI override.
 """
 import numpy as np
 from bispm import uniform_runtime as ur,archive_io as ar
 from bispm.features import DIMS,build_sets
 from bispm.regions import fractional_report
 identity=ur.binding(c,bases,prov,evidence_kind);bh=ar.digest(ar.dumps(identity))
 check((run/'uniform/UNIFORM_IDENTITY.json').read_bytes()==ar.dumps(identity),'Uniform binding')
 attempt=read(run/('ATTEMPT_'+VNAME));plan=identity['plan']
 expected={'uniform/units/'+ar.dataset_key(m)+'.zip' for m in plan}
 actual={'uniform/units/'+p.name for p in (run/'uniform/units').glob('*.zip')}
 check(actual==expected,'Archive coverage mismatch')
 check(expected<=set(attempt['files_sha256']),'Attempt coverage mismatch')
 for mode in ['heterogeneous','homogeneous']:
  dest=out/mode;dest.mkdir();features={k:[] for k in DIMS};labels=[];groups=[];keys=[];windows=[]
  selected=[m for m in plan if m['mode']==mode]
  check(len(selected)==c['base_draws']*len(c['models'])*c['repeats'],'Mode count')
  for j,meta in enumerate(selected):
   rel='uniform/units/'+ar.dataset_key(meta)+'.zip';p=run/rel
   check(sha(p)==attempt['files_sha256'][rel],'Archive differs from completed V1: '+rel)
   r,_=ur.read_unit(p,c,bases[meta['base_draw']],meta,bh,evidence_kind)
   fs=build_sets(r['behavior'],c['participants'])
   for k in DIMS:features[k].append(fs[k])
   labels.append(c['models'].index(meta['model']));groups.append(meta['base_draw']);keys.append([meta['model'],meta['base_draw'],meta['repeat']])
   windows.extend({k:v for k,v in row.items() if k!='participants'} for row in r['derived']['windows'])
   if (j+1)%256==0:print(mode,'validated behavioral datasets',j+1,'/',len(selected),flush=True)
  X={k:np.asarray(v) for k,v in features.items()};y=np.asarray(labels);g=np.asarray(groups)
  np.savez_compressed(dest/'behavioral_features.npz',**X,y=y,groups=g);save(dest/'ROW_KEYS.json',keys)
  save(dest/'INDEXED_WINDOWS.json',windows)
  del X,y,g,windows,features
 # Both modes have passed archive decoding and feature validation before any fit.
 for mode in ['heterogeneous','homogeneous']:
  dest=out/mode
  with np.load(dest/'behavioral_features.npz',allow_pickle=False) as saved:
   X={k:saved[k] for k in DIMS};y=saved['y'];g=saved['groups']
  keys=read(dest/'ROW_KEYS.json');windows=read(dest/'INDEXED_WINDOWS.json')
  print(mode,'starting evaluation',flush=True)
  pred,audit,folds,result=fit_mode(X,y,g,c,evaluate,bootstrap)
  np.savez_compressed(dest/'predictions.npz',**pred);save(dest/'FIT_AUDIT.json',audit);save(dest/'RESULT.json',result)
  save(dest/'FOLDS_USED.json',{str(k):v for k,v in folds.items()})
  confusion={}
  for name,q in pred.items():
   m=np.zeros((7,7),dtype=int);np.add.at(m,(y,np.argmax(q,axis=1)),1);confusion[name]=m.tolist()
  save(dest/'CONFUSION.json',dict(class_order=c['models'],counts=confusion))
  keyed={name:{tuple(k):q[i] for i,k in enumerate(keys)} for name,q in pred.items()}
  slices={}
  for row in windows:slices.setdefault((row['direction'],row['window']),[]).append(row)
  regions=[]
  for ix,rows in sorted(slices.items()):
   for flag in ['P','B','U']:regions.append(fractional_report(rows,keyed,c,flag,contrasts=(('standard','joint'),('repeated','joint'))))
  save(dest/'INDEXED_REGIONS.json',regions)
  save(dest/'MODE_COMPLETE.json',dict(mode=mode,primary=mode=='heterogeneous',evidence_kind=evidence_kind,files_sha256={p.name:sha(p) for p in dest.iterdir() if p.is_file()},authorization_scope='see parent F1.json for scientific runs; fabricated fixtures confer no authority'))
 save(out/'COMPLETE.json',dict(modes=['heterogeneous','homogeneous'],primary='heterogeneous',evidence_kind=evidence_kind,literature_pass=False,no_cross_mode_rescue=True))

def fit(driver,approved,out,c,run,review):
 from bispm.evaluation import evaluate,bootstrap
 check(c['base_draws']==256 and c['repeats']==10 and c['participants']==60 and len(c['models'])==7,'Frozen production scale')
 f=read(approved/'F0.json');prov=dict(sha256=f['candidate']['input_sha256'],environment=f['candidate']['required_environment'],producer_id='F0_driver_0_1:'+sha(approved/'F0.json'))
 return _collect_and_fit(out,c,run,read(driver/'evidence/BASE_DRAWS.json'),prov,'instrumented_runtime',evaluate,bootstrap)

def execute_authorized(candidate_path,approval_path,contract,driver,approved,c,run,r):
 check(read(candidate_path)==contract,'Candidate mismatch');authorization(read(approval_path),sha(candidate_path))
 # One lock per scientific collection, shared even across entry-package copies.
 # Interrupted or failed attempts retain it for explicit review. No auto-resume.
 lock=approved/'F1_FIT_ACTIVE.lock'
 fd=os.open(lock,os.O_CREAT|os.O_EXCL|os.O_WRONLY)
 with os.fdopen(fd,'w') as f:json.dump(dict(candidate_sha256=sha(candidate_path),pid=os.getpid()),f)
 out=ROOT/('fit_'+stamp());out.mkdir()
 save(out/'F1.json',dict(candidate=contract,candidate_sha256=sha(candidate_path),approval=read(approval_path),issued_utc=datetime.now(timezone.utc).isoformat(),stage_B_authorized=True))
 try:fit(driver,approved,out,c,run,r)
 except BaseException as exc:
  save(out/'FAILED.json',dict(error_type=type(exc).__name__,review_required=True,lock_retained=str(lock)))
  raise
 lock.unlink()
 return out

def main():
 p=argparse.ArgumentParser();p.add_argument('command',choices=['review','fit']);p.add_argument('--driver',type=Path,required=True);p.add_argument('--approved',type=Path,required=True);p.add_argument('--candidate',type=Path);p.add_argument('--approval',type=Path);a=p.parse_args()
 driver=a.driver.resolve();approved=a.approved.resolve();c,run,r=verify(driver,approved)
 contract=dict(kind='F1 fitting entry candidate',entry_manifest_sha256=sha(ROOT/'MANIFEST.json'),review_sha256=sha(ROOT/'evidence/F1_REVIEW.json'),f0_sha256=r['f0_sha256'],v1_sha256=r['v1_sha256'],attempt_sha256=r['attempt_sha256'],frozen_input_sha256=r['frozen_input_sha256'],modes=['heterogeneous','homogeneous'],primary='heterogeneous',stage_B_authorized=False)
 if a.command=='review':
  out=ROOT/('review_'+stamp());out.mkdir();save(out/'F1_CANDIDATE.json',contract);print('Candidate:',out/'F1_CANDIDATE.json');print('No F1 issued; no archive decoding or scientific fits.');return
 check(a.candidate is not None and a.approval is not None,'Candidate and explicit approval required')
 out=execute_authorized(a.candidate,a.approval,contract,driver,approved,c,run,r)
 print('Completed:',out)
if __name__=='__main__':main()
