import unittest, subprocess, sys, json, tempfile, itertools
from pathlib import Path
from unittest.mock import patch
import numpy as np
from bispm.rng import stream
from bispm.provenance import verify,sha
from test_implementation import C,BASE,params
from bispm.protocol import generate_dataset
class CoverageChecks(unittest.TestCase):
 def test_stream_restart_in_separate_process(self):
  code="from bispm.rng import stream; import json; print(json.dumps(stream(505001,'M3',7,'activation').random(12).tolist()))"
  root=Path(__file__).resolve().parents[1]
  a=subprocess.check_output([sys.executable,'-c',code],cwd=root)
  b=subprocess.check_output([sys.executable,'-c',code],cwd=root)
  self.assertEqual(a,b)
  np.testing.assert_array_equal(json.loads(a),stream(505001,'M3',7,'activation').random(12))
 def test_rng_state_serialized_continuation(self):
  a=stream(505001,'fixture');a.random(9);state=json.loads(json.dumps(a.bit_generator.state));expected=a.random(12)
  b=stream(1);b.bit_generator.state=state;np.testing.assert_array_equal(expected,b.random(12))
 def test_declared_group_keys_and_process_streams(self):
  keys=list(itertools.product(range(256),C['models'],range(10),['homogeneous','heterogeneous']))
  self.assertEqual(len(keys),35840);self.assertEqual(len(set(keys)),len(keys))
  for g in range(256):self.assertEqual(sum(k[0]==g for k in keys),140)
  processes=['activation','background_event','background_noise','readout','category']
  states=[json.dumps(stream(505001,'M3',0,'heterogeneous',0,0,'B','none',p).bit_generator.state,sort_keys=True) for p in processes]
  self.assertEqual(len(set(states)),5)
 def test_shared_parameters_with_protocol_doubles(self):
  seen=[]
  def train(w,m,t,p,*args):
   seen.append(p);return w.copy(),m.copy(),np.ones_like(w),np.zeros_like(w),np.zeros_like(w),np.zeros_like(w)
  def tick(w,m,p,*args,**kw):seen.append(p);return w.copy(),m.copy()
  with patch('bispm.protocol.mo.train',side_effect=train),patch('bispm.protocol.mo.retention_tick',side_effect=tick),patch('bispm.protocol.sample_block',return_value=np.array([[10,8,2],[10,8,2]])):
   _,d,_=generate_dataset(BASE,dict(C,participants=2),'M3',0,0,'heterogeneous')
  self.assertEqual(len(seen),592);self.assertTrue(all(p is seen[0] for p in seen));self.assertIs(d['B']['parameters'],d['C']['parameters'])
 def test_manifest_config_lock_missing_and_spaces(self):
  with tempfile.TemporaryDirectory(prefix='coverage path with spaces ') as tmp:
   root=Path(tmp);names=['source.py','config.json','requirements.lock']
   for name in names:(root/name).write_text('original')
   (root/'PACKAGE_MANIFEST.json').write_text(json.dumps({'sha256':{n:sha(root/n) for n in names}}));verify(root)
   for name in names:
    (root/name).write_text('changed')
    with self.assertRaises(RuntimeError):verify(root)
    (root/name).write_text('original');(root/name).unlink()
    with self.assertRaises(RuntimeError):verify(root)
    (root/name).write_text('original')
