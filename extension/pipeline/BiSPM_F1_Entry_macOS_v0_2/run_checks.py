"""Default: software fixtures plus read-only Mac review; never a scientific fit."""
import argparse,contextlib,hashlib,io,json,os,platform,sys,time,traceback,unittest,zipfile
from pathlib import Path
from datetime import datetime,timezone
ROOT=Path(__file__).resolve().parent
sys.path.insert(0,str(ROOT))
import entry
class Tee:
 def __init__(self,*streams):self.streams=streams
 def write(self,x):
  for s in self.streams:s.write(x);s.flush()
 def flush(self):
  for s in self.streams:s.flush()
def ids(suite):
 for t in suite:
  if isinstance(t,unittest.TestSuite):yield from ids(t)
  else:yield t.id()
def main():
 p=argparse.ArgumentParser();p.add_argument('--driver',type=Path,required=True);p.add_argument('--approved',type=Path,required=True);p.add_argument('--software-only',action='store_true');a=p.parse_args()
 driver=a.driver.resolve();approved=a.approved.resolve()
 manifest=entry.read(ROOT/'MANIFEST.json')
 for n,h in manifest.items():entry.check(entry.sha(ROOT/n)==h,'Package mismatch: '+n)
 # Check every frozen input before importing test fixtures from that release.
 r=entry.read(ROOT/'evidence/F1_REVIEW.json')
 for n,h in r['frozen_input_sha256'].items():entry.check(entry.sha(driver/n)==h,'Frozen source mismatch: '+n)
 release=driver/'preparation/release'
 sys.path.insert(0,str(release));sys.path.insert(0,str(release/'tests'))
 os.environ['BISPM_DRIVER']=str(driver)
 out=ROOT/('review_'+entry.stamp());out.mkdir();fixtures=out/'fixtures';fixtures.mkdir();os.environ['BISPM_FIXTURE_DIR']=str(fixtures)
 suite=unittest.defaultTestLoader.loadTestsFromNames(['test_entry','test_integration']);test_ids=list(ids(suite))
 from bispm.provenance import environment
 env=environment();start=time.monotonic()
 with (out/'tests.txt').open('w') as log, (out/'fixture_progress.txt').open('w') as progress:
  tee=Tee(sys.stdout,log)
  with contextlib.redirect_stdout(progress),contextlib.redirect_stderr(progress):result=unittest.TextTestRunner(stream=tee,verbosity=2).run(suite)
 record=dict(kind='F1 entry integration review',created_utc=datetime.now(timezone.utc).isoformat(),tests_run=result.testsRun,test_ids=test_ids,failures=len(result.failures),errors=len(result.errors),skipped=len(result.skipped),elapsed_seconds=time.monotonic()-start,environment=env,required_environment_match=env==entry.read(ROOT/'evidence/F0_CANDIDATE.json')['required_environment'],software_tests_only=True,scientific_generation_run=False,classifiers_fitted=False,stage_B_authorized=False,entry_manifest_sha256=entry.sha(ROOT/'MANIFEST.json'),source_sha256=manifest,tests_sha256=entry.sha(out/'tests.txt'),review_status='software_only_requested' if a.software_only else 'pending',f0_platform_checks=None)
 if result.wasSuccessful() and not a.software_only:
  try:
   c,run,review=entry.verify(driver,approved)
   contract=dict(kind='F1 fitting entry candidate',entry_manifest_sha256=entry.sha(ROOT/'MANIFEST.json'),review_sha256=entry.sha(ROOT/'evidence/F1_REVIEW.json'),f0_sha256=review['f0_sha256'],v1_sha256=review['v1_sha256'],attempt_sha256=review['attempt_sha256'],frozen_input_sha256=review['frozen_input_sha256'],modes=['heterogeneous','homogeneous'],primary='heterogeneous',stage_B_authorized=False)
   entry.save(out/'F1_CANDIDATE.json',contract)
   record.update(review_status='passed',candidate_sha256=entry.sha(out/'F1_CANDIDATE.json'),f0_platform_checks=dict(frozen_validate_f0=True,scope_and_nested_approval=True,candidate_bytes_and_frozen_inputs=True,p0_plan_and_bases=True,exact_runtime_environment=True,outer_and_inner_folds=True,completed_v1_and_attempt_binding=True))
  except Exception as exc:
   record.update(review_status='failed',review_error=type(exc).__name__+': '+str(exc));(out/'REVIEW_ERROR.txt').write_text(traceback.format_exc())
 elif not result.wasSuccessful():record['review_status']='tests_failed'
 # Recheck frozen bytes after fixtures; no silent source modification permitted.
 record['frozen_sources_unchanged_after_tests']=all(entry.sha(driver/n)==h for n,h in r['frozen_input_sha256'].items())
 if not record['frozen_sources_unchanged_after_tests']:record['review_status']='failed'
 entry.save(out/'RESULT.json',record)
 entry.save(out/'EVIDENCE_SHA256.json',{str(p.relative_to(out)):entry.sha(p) for p in sorted(out.rglob('*')) if p.is_file()})
 with zipfile.ZipFile(out/'review_evidence.zip','w',zipfile.ZIP_DEFLATED) as z:
  for p in sorted(out.rglob('*')):
   if p.is_file() and p.name!='review_evidence.zip':z.write(p,p.relative_to(out))
 print('Review status:',record['review_status']);print('Upload:',out/'review_evidence.zip');print('No scientific F1 issued; no scientific generation or fitting performed.')
 if record['review_status'] not in ('passed','software_only_requested'):raise SystemExit(1)
if __name__=='__main__':main()
