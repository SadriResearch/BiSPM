import copy,json,tempfile,unittest
from pathlib import Path
from unittest.mock import patch
import prepare as p
class PreparationChecks(unittest.TestCase):
 def test_nested_folds_and_leak_rejection(self):
  c=p.read(p.ROOT/'release/config.json');f=p.folds(c);p.validate_folds(f,c)
  x=copy.deepcopy(f);held=next(g for g,v in f['outer'].items() if v==0);x['inner_by_outer']['0'][held]=0
  with self.assertRaises(ValueError):p.validate_folds(x,c)
 def test_mac_evidence_and_source_identity(self):
  v=p.evidence(p.ROOT);self.assertEqual(v['tests_run'],94);self.assertEqual(len(v['source_sha256']),31)
 def test_missing_artifact_rejected_by_integrity(self):
  with tempfile.TemporaryDirectory() as td:
   root=Path(td);(root/'x').write_text('original');out=root/'snapshot';out.mkdir()
   p.dump(out/'STAGING_MANIFEST.json',{'input_sha256':{'x':p.sha(root/'x')},'artifact_sha256':{}})
   (root/'x').write_text('changed')
   with self.assertRaises(ValueError):p.check_snapshot(out,root)
 def test_no_generation_or_fitting_on_preparation(self):
  from bispm import protocol,evaluation
  with patch.object(protocol,'generate_dataset',side_effect=AssertionError('forbidden')),patch.object(evaluation,'evaluate',side_effect=AssertionError('forbidden')):
   c=p.read(p.ROOT/'release/config.json');self.assertEqual(len(p.base_draws(c)),256);self.assertEqual(len(p.plan(c)),35840);self.assertEqual(len(p.stress_plan(c)),447);p.validate_folds(p.folds(c),c)
