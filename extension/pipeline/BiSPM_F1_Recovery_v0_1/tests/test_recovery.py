import importlib.util,json,sys,tempfile,unittest
from pathlib import Path
from unittest.mock import patch
from types import SimpleNamespace
import numpy as np
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))
import recovery,optimizer
# The immutable reference package is copied into this review-only fixture path.
sys.path.insert(0,str(ROOT/'reference/release'))
from bispm.features import DIMS

def load(name,p):return recovery.load(name,p)
class RecoveryChecks(unittest.TestCase):
 def test_exact_patch_and_preserved_scoring(self):
  recovery.package_check();a=load('bispm.refcheck',ROOT/'reference/evaluation.py');b=load('bispm.newcheck',ROOT/'recovery_evaluation.py')
  import inspect
  for n in ['gate','bootstrap','fold_map','probabilities','row_loss','balanced_loss']:self.assertEqual(inspect.getsource(getattr(a,n)),inspect.getsource(getattr(b,n)))
 def test_fabricated_selection_outputs_and_context(self):
  a=load('bispm.refroute',ROOT/'reference/evaluation.py');b=load('bispm.newroute',ROOT/'recovery_evaluation.py');contexts=[]
  class Fake:
   def fit(self,X,y):return self
   def predict_proba(self,X):return np.full((len(X),7),1/7)
  a.estimator=b.estimator=lambda *args:Fake()
  b.RECOVERY_FIT=lambda e,x,y,ctx:(contexts.append(ctx),e.fit(x,y))[1]
  g=np.repeat(np.arange(10),7);y=np.tile(np.arange(7),10);X={k:np.zeros((70,d)) for k,d in DIMS.items()};c=dict(split_seed=1,inner_seed=2,forest_seed=3,C_grid=[.01,.1],leaf_grid=[2])
  p,au,f=a.evaluate(X,y,g,c);q,bu,h=b.evaluate(X,y,g,c)
  self.assertEqual(au,bu);self.assertEqual(f,h)
  for k in p:np.testing.assert_array_equal(p[k],q[k])
  self.assertEqual({x['outer_fold'] for x in contexts},set(range(5)))
  self.assertEqual({x['inner_fold'] for x in contexts if x['phase']=='inner'},set(range(4)))
  self.assertEqual({x['kind'] for x in contexts},{'logistic','forest'})
  self.assertEqual(sum(x['phase']=='outer_refit' for x in contexts),65)
 def test_real_fabricated_logistic_options_and_restoration(self):
  e=load('bispm.realfixture',ROOT/'recovery_evaluation.py').estimator('logistic',.01,1)
  rng=np.random.default_rng(37);X=rng.normal(size=(140,3));y=np.tile(np.arange(7),20);events=[];original=optimizer._logistic.optimize.minimize
  optimizer.fit(e,X,y,dict(kind='logistic',mode='fabricated'),events.append)
  self.assertIs(optimizer._logistic.optimize.minimize,original)
  self.assertEqual([x for x in events if x['event']=='optimizer_options'][0]['options'],dict(optimizer.EXPECTED,maxfun=100000))
  self.assertTrue([x for x in events if x['event']=='optimizer_return'][0]['success'])
 def test_optimizer_failure_is_logged_and_restored(self):
  original=optimizer._logistic.optimize.minimize;events=[]
  class Bad:
   def fit(self,X,y):
    return optimizer._logistic.optimize.minimize(None,np.zeros(2),method='WRONG',jac=True,options=optimizer.EXPECTED)
  with self.assertRaises(ValueError):optimizer.fit(Bad(),np.zeros((7,2)),np.arange(7),dict(kind='logistic'),events.append)
  self.assertIs(optimizer._logistic.optimize.minimize,original);self.assertEqual(events[-1]['event'],'fit_failed')
 def test_unsuccessful_result_rejected(self):
  fake=lambda *a,**k:SimpleNamespace(success=False,status=1,message='limit',nit=1,nfev=2,njev=2,x=np.zeros(2),fun=1.,jac=np.ones(2))
  class E:
   def fit(self,X,y):return optimizer._logistic.optimize.minimize(None,np.zeros(2),method='L-BFGS-B',jac=True,options=optimizer.EXPECTED)
  with patch.object(optimizer._logistic.optimize,'minimize',fake):
   with self.assertRaises(RuntimeError):optimizer.fit(E(),np.zeros((7,2)),np.arange(7),dict(kind='logistic'),lambda x:None)
   self.assertIs(optimizer._logistic.optimize.minimize,fake)
 def test_approval_exact_scope_digest_operator(self):
  a=dict(approved=True,candidate_sha256='abc',scope=recovery.SCOPE,operator='Behzad');recovery.authorization(a,'abc')
  for key,value in [('approved',False),('candidate_sha256','wrong'),('scope','fitting_only_frozen_v05_both_modes'),('operator','')]:
   with self.assertRaises(ValueError):recovery.authorization(dict(a,**{key:value}),'abc')
 def execution(self,fail=False):
  tmp=tempfile.TemporaryDirectory();self.addCleanup(tmp.cleanup);p=Path(tmp.name);approved=p/'approved';approved.mkdir();(approved/'F1_FIT_ACTIVE.lock').write_text('preserve')
  candidate=p/'candidate.json';recovery.save(candidate,{'test':'fixture'});approval=p/'approval.json';recovery.save(approval,dict(approved=True,candidate_sha256=recovery.sha(candidate),scope=recovery.SCOPE,operator='fixture'))
  verified=(None,None,None,None,{'test':'fixture'})
  def run(*args):
   out=args[-1]
   if fail:raise RuntimeError('deliberate interruption')
   recovery.save(out/'COMPLETE.json',{'fabricated':True})
  with patch.object(recovery,'ROOT',p),patch.object(recovery,'run_fits',run):
   if fail:
    with self.assertRaises(RuntimeError):recovery.execute(candidate,approval,verified,p,approved)
   else:recovery.execute(candidate,approval,verified,p,approved)
   with self.assertRaises(FileExistsError):recovery.execute(candidate,approval,verified,p,approved)
  self.assertEqual((approved/'F1_FIT_ACTIVE.lock').read_text(),'preserve');self.assertTrue((approved/'F1_RECOVERY_ACTIVE.lock').exists())
  return p
 def test_success_single_use_preserves_original(self):
  p=self.execution();self.assertEqual(len(list(p.glob('recovery_fit_*/RECOVERY_COMPLETE.json'))),1)
 def test_failure_keeps_lock_and_no_completion(self):
  p=self.execution(True);self.assertEqual(len(list(p.glob('recovery_fit_*/FAILED.json'))),1);self.assertFalse(list(p.glob('recovery_fit_*/RECOVERY_COMPLETE.json')))
if __name__=='__main__':unittest.main()
