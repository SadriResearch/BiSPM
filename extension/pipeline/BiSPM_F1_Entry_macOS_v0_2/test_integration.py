"""Entry integration uses fabricated archives and predictions, never scientific fits."""
import copy,json,os,shutil,tempfile,unittest
from pathlib import Path
from unittest.mock import patch
import numpy as np
import entry
from bispm import archive_io as ar,uniform_runtime as ur
from bispm.evaluation import bootstrap
from bispm.features import DIMS,build_sets
from test_archive import small,provenance
from test_implementation import BASE
from test_uniform_runtime import producer

DRIVER=Path(os.environ['BISPM_DRIVER']).resolve()
K='fabricated_fixture'

def write(p,x):p.write_text(json.dumps(x,indent=2,allow_nan=False)+'\n')
def fake_evaluate(X,y,g,c):
 assert set(X)==set(DIMS)
 for k,d in DIMS.items():assert X[k].shape==(len(y),d) and np.isfinite(X[k]).all()
 out={}
 for i,name in enumerate(list(DIMS)+['best_single','nonlinear_joint','benchmark']):
  q=np.full((len(y),7),.03);q[np.arange(len(y)),y]=.5+.01*i;q/=q.sum(1,keepdims=True);out[name]=q
 return out,[dict(fabricated=True,no_estimator_fit=True)],{int(v):0 for v in np.unique(g)}

class IntegrationChecks(unittest.TestCase):
 @classmethod
 def setUpClass(cls):
  cls.tmp=tempfile.TemporaryDirectory();cls.fixture=Path(cls.tmp.name)/'run';cls.fixture.mkdir()
  cls.c=small();cls.bases=[copy.deepcopy(BASE)];cls.prov=provenance()
  ur.run_units(cls.fixture/'uniform',cls.c,cls.bases,cls.prov,producer,evidence_kind=K)
  write(cls.fixture/('ATTEMPT_'+entry.VNAME),dict(files_sha256={str(p.relative_to(cls.fixture)):entry.sha(p) for p in cls.fixture.rglob('*.zip')}))
 @classmethod
 def tearDownClass(cls):cls.tmp.cleanup()
 def setup(self,td):
  run=Path(td)/'run';shutil.copytree(self.fixture,run);out=Path(td)/'out';out.mkdir();return run,out
 def work(self,run,out,evaluator=fake_evaluate):
  with patch('bispm.evaluation.evaluate',side_effect=AssertionError('scientific fit forbidden')),patch('bispm.protocol.generate_dataset',side_effect=AssertionError('scientific generation forbidden')):
   entry._collect_and_fit(out,self.c,run,self.bases,self.prov,K,evaluator,bootstrap)
 def test_archive_to_features_predictions_regions_and_serialization(self):
  with tempfile.TemporaryDirectory() as td:
   run,out=self.setup(td);before={str(p.relative_to(run)):entry.sha(p) for p in run.rglob('*') if p.is_file()}
   self.work(run,out)
   self.assertEqual(before,{str(p.relative_to(run)):entry.sha(p) for p in run.rglob('*') if p.is_file()})
   summary={}
   binding=ur.binding(self.c,self.bases,self.prov,K);bh=ar.digest(ar.dumps(binding))
   for mode in ('heterogeneous','homogeneous'):
    d=out/mode;complete=entry.read(d/'MODE_COMPLETE.json')
    self.assertEqual(complete['evidence_kind'],K)
    for name,h in complete['files_sha256'].items():self.assertEqual(entry.sha(d/name),h)
    with np.load(d/'behavioral_features.npz') as z:
     self.assertEqual(set(z.files),set(DIMS)|{'y','groups'})
     selected=[m for m in binding['plan'] if m['mode']==mode]
     for i,m in enumerate(selected):
      record,_=ur.read_unit(run/'uniform/units'/(ar.dataset_key(m)+'.zip'),self.c,BASE,m,bh,K)
      for k,a in build_sets(record['behavior'],2).items():np.testing.assert_array_equal(z[k][i],a)
     self.assertEqual(len(z['y']),7)
    regions=entry.read(d/'INDEXED_REGIONS.json');self.assertEqual(len(regions),42)
    self.assertEqual({r['index']['mode'] for r in regions},{mode})
    conf=entry.read(d/'CONFUSION.json');self.assertEqual(len(conf['counts']),13)
    for matrix in conf['counts'].values():self.assertEqual(sum(map(sum,matrix)),7)
    result=entry.read(d/'RESULT.json');self.assertFalse(result['gate']['stage_B_authorized']);self.assertFalse(result['gate']['literature_pass'])
    summary[mode]=dict(datasets=7,feature_dimensions=DIMS,region_reports=42,prediction_sets=13,serialized_result=result)
   self.assertFalse(entry.read(out/'COMPLETE.json')['literature_pass'])
   path=os.environ.get('BISPM_FIXTURE_DIR')
   if path:
    dest=Path(path)/'archive_entry_fixture';shutil.copytree(out,dest)
    write(Path(path)/'INTEGRATION_SUMMARY.json',dict(evidence_kind=K,scientific_generation=False,scientific_fitting=False,modes=summary))
 def test_missing_extra_and_corrupt_archives_stop_before_evaluation(self):
  for fault in ('missing','extra','corrupt','identity'):
   with self.subTest(fault=fault),tempfile.TemporaryDirectory() as td:
    run,out=self.setup(td);first=next((run/'uniform/units').glob('*.zip'))
    if fault=='missing':first.unlink()
    if fault=='extra':(first.parent/'extra.zip').write_bytes(b'bad')
    if fault=='corrupt':first.write_bytes(b'bad')
    if fault=='identity':(run/'uniform/UNIFORM_IDENTITY.json').write_bytes(b'bad')
    def forbidden(*a):self.fail('evaluation reached corrupt archive')
    with self.assertRaises(ValueError):self.work(run,out,forbidden)
    self.assertFalse((out/'COMPLETE.json').exists())
 def test_rehashed_invalid_archive_still_rejected(self):
  with tempfile.TemporaryDirectory() as td:
   run,out=self.setup(td);first=sorted((run/'uniform/units').glob('*.zip'))[0];first.write_bytes(b'not a zip')
   p=run/('ATTEMPT_'+entry.VNAME);x=entry.read(p);x['files_sha256'][str(first.relative_to(run))]=entry.sha(first);write(p,x)
   from zipfile import BadZipFile
   with self.assertRaises((ValueError,BadZipFile)):self.work(run,out,lambda *a:self.fail('invalid archive reached evaluator'))
   self.assertFalse((out/'COMPLETE.json').exists())
 def test_failed_serialization_has_no_completion_marker(self):
  def invalid(*a):p,audit,f=fake_evaluate(*a);return p,[dict(invalid=float('nan'))],f
  with tempfile.TemporaryDirectory() as td:
   run,out=self.setup(td)
   with self.assertRaises(ValueError):self.work(run,out,invalid)
   self.assertFalse((out/'heterogeneous/MODE_COMPLETE.json').exists());self.assertFalse((out/'COMPLETE.json').exists())
 def test_frozen_production_scale_cannot_use_fixture_config(self):
  with self.assertRaisesRegex(ValueError,'Frozen production scale'):entry.fit(DRIVER,Path('.'),Path('.'),self.c,Path('.'),{})

class ApprovalAndPlatformChecks(unittest.TestCase):
 def test_frozen_f0_validator_scope_hash_approval_and_platform(self):
  # Construct a memory-only F0-shaped fixture. Never call issue_f0 or generate.
  c=entry.read(entry.ROOT/'evidence/F0_CANDIDATE.json')
  import importlib.util
  spec=importlib.util.spec_from_file_location('fixture_driver',DRIVER/'driver.py');d=importlib.util.module_from_spec(spec);spec.loader.exec_module(d)
  h=entry.sha(entry.ROOT/'evidence/F0_CANDIDATE.json')
  f=dict(kind='F0 generation and validity only',candidate=c,candidate_sha256=h,scientific_generation_authorized=True,stage_B_authorized=False,approval=dict(candidate_sha256=h,operator='FABRICATED TEST',decision_text='fixture only',scope='generation_and_validity_only',approved=True))
  with patch.object(d,'environment',return_value=c['required_environment']):
   config,bases=d.validate_f0(f,DRIVER);self.assertEqual(config['base_draws'],256);self.assertEqual(len(bases),256)
   for fault in ('scope','candidate_digest','approval_scope'):
    bad=copy.deepcopy(f)
    if fault=='scope':bad['stage_B_authorized']=True
    if fault=='candidate_digest':bad['candidate_sha256']='0'*64
    if fault=='approval_scope':bad['approval']['scope']='fitting_only_frozen_v05_both_modes'
    with self.subTest(fault=fault),self.assertRaises(ValueError):d.validate_f0(bad,DRIVER)
  wrong=copy.deepcopy(c['required_environment']);wrong['platform']='wrong platform'
  with patch.object(d,'environment',return_value=wrong),self.assertRaisesRegex(ValueError,'runtime environment changed'):d.validate_f0(f,DRIVER)
 def test_wrapper_delegates_f0_validation_without_issuing(self):
  from types import SimpleNamespace
  import importlib.util
  calls=[];module=SimpleNamespace(validate_f0=lambda f,r:(calls.append((f,r)) or ('c','b')))
  spec=SimpleNamespace(loader=SimpleNamespace(exec_module=lambda m:None))
  with patch.object(importlib.util,'spec_from_file_location',return_value=spec),patch.object(importlib.util,'module_from_spec',return_value=module):
   self.assertEqual(entry.validate_bound_f0(DRIVER,{'fixture':True}),('c','b'))
  self.assertEqual(calls,[({'fixture':True},DRIVER)])
 def lifecycle(self,td):
  root=Path(td);approved=root/'approved';approved.mkdir();candidate=root/'candidate.json';approval=root/'approval.json'
  contract={'fabricated_fixture':True};write(candidate,contract)
  write(approval,dict(candidate_sha256=entry.sha(candidate),approved=True,scope='fitting_only_frozen_v05_both_modes',operator='FABRICATED TEST'))
  return root,approved,candidate,approval,contract
 def test_existing_collection_lock_prevents_f1_issue(self):
  with tempfile.TemporaryDirectory() as td:
   root,a,c,p,contract=self.lifecycle(td);(a/'F1_FIT_ACTIVE.lock').write_text('existing')
   with patch.object(entry,'ROOT',root),patch.object(entry,'fit',side_effect=AssertionError('must not fit')):
    with self.assertRaises(FileExistsError):entry.execute_authorized(c,p,contract,DRIVER,a,{},a,{})
   self.assertFalse(list(root.glob('fit_*')))
 def test_interruption_retains_lock_and_blocks_restart(self):
  with tempfile.TemporaryDirectory() as td:
   root,a,c,p,contract=self.lifecycle(td)
   with patch.object(entry,'ROOT',root),patch.object(entry,'fit',side_effect=KeyboardInterrupt('fixture')):
    with self.assertRaises(KeyboardInterrupt):entry.execute_authorized(c,p,contract,DRIVER,a,{},a,{})
    self.assertTrue((a/'F1_FIT_ACTIVE.lock').exists())
    with self.assertRaises(FileExistsError):entry.execute_authorized(c,p,contract,DRIVER,a,{},a,{})
   self.assertEqual(len(list(root.glob('fit_*/FAILED.json'))),1)
 def test_success_releases_lock_and_no_generation_called(self):
  with tempfile.TemporaryDirectory() as td:
   root,a,c,p,contract=self.lifecycle(td)
   with patch.object(entry,'ROOT',root),patch.object(entry,'fit',return_value=None) as fit:
    out=entry.execute_authorized(c,p,contract,DRIVER,a,{},a,{})
    fit.assert_called_once()
   self.assertFalse((a/'F1_FIT_ACTIVE.lock').exists());self.assertTrue((out/'F1.json').exists())
