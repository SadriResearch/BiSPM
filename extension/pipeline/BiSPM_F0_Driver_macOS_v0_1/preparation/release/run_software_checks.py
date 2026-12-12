"""Fabricated-input checks only; no call to scientific generate_dataset/evaluate."""
import json,unittest,io,os
from datetime import datetime,timezone
from pathlib import Path
from bispm.provenance import environment,sha
ROOT=Path(__file__).resolve().parent
out=ROOT/('software_checks_'+datetime.now(timezone.utc).strftime('%Y%m%d_%H%M%S_%f'));out.mkdir(exist_ok=False)
os.environ['BISPM_SOFTWARE_EVIDENCE']=str(out)
def ids(suite):
    return [item.id() for group in suite for item in (flatten(group))]
def flatten(x):
    if isinstance(x,unittest.TestSuite):
        return [t for child in x for t in flatten(child)]
    return [x]
suite=unittest.defaultTestLoader.discover(str(ROOT/'tests'));test_ids=ids(suite);log=io.StringIO();r=unittest.TextTestRunner(stream=log,verbosity=2).run(suite)
text=log.getvalue();print(text);(out/'tests.txt').write_text(text)
result={'software_tests_only':True,'memory_simulations_run':False,'scientific_classifier_fits_run':False,'stage_B_authorized':False,'test_ids':test_ids,'tests_run':r.testsRun,'failures':len(r.failures),'errors':len(r.errors),'environment':environment(),'source_sha256':{str(p.relative_to(ROOT)):sha(p) for p in sorted(ROOT.rglob('*.py')) if '.venv' not in p.parts and '__pycache__' not in p.parts}}
(out/'RESULT.json').write_text(json.dumps(result,indent=2,allow_nan=False));print('Software check evidence:',out)
raise SystemExit(0 if r.wasSuccessful() else 1)
