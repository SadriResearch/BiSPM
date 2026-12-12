from pathlib import Path
import datetime,json,platform,sys,unittest
import recovery
ROOT=Path(__file__).resolve().parent
recovery.package_check()
out=ROOT/('checks_'+recovery.stamp());out.mkdir()
suite=unittest.defaultTestLoader.discover(str(ROOT/'tests'))
def ids(s):
 for t in s:
  if isinstance(t,unittest.TestSuite):yield from ids(t)
  else:yield t.id()
test_ids=list(ids(suite))
with (out/'tests.txt').open('w') as f:r=unittest.TextTestRunner(stream=f,verbosity=2).run(suite)
import numpy,scipy,sklearn,joblib,threadpoolctl
result=dict(tests_run=r.testsRun,failures=len(r.failures),errors=len(r.errors),test_ids=test_ids,software_tests_only=True,scientific_fits_run=False,stage_B_authorized=False,environment=dict(python=platform.python_version(),platform=platform.platform(),numpy=numpy.__version__,scipy=scipy.__version__,sklearn=sklearn.__version__,joblib=joblib.__version__,threadpoolctl=threadpoolctl.__version__),input_sha256=recovery.read(ROOT/'MANIFEST.json'),manifest_sha256=recovery.sha(ROOT/'MANIFEST.json'),tests_sha256=recovery.sha(out/'tests.txt'))
recovery.save(out/'RESULT.json',result);print((out/'tests.txt').read_text());print('Software evidence:',out)
sys.exit(0 if r.wasSuccessful() else 1)
