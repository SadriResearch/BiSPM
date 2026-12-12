"""Review controls using fabricated protocol data only."""
import copy,io,json,sys,tempfile,unittest,time
from pathlib import Path
from unittest.mock import patch,Mock
import driver as d
sys.path.insert(0,str(d.RELEASE/'tests'))
from test_archive import small,provenance
from test_implementation import BASE
from test_uniform_runtime import producer
from test_runtime import backend

class DriverChecks(unittest.TestCase):
    def test_p0_candidate_and_tampering(self):
        c=d.candidate();d.validate_candidate(c)
        c['input_sha256']['driver.py']='0'*64
        with self.assertRaises(ValueError):d.validate_candidate(c)
    def test_approval_scope_and_environment(self):
        c=d.candidate()
        with tempfile.TemporaryDirectory() as td:
            td=Path(td);cp=td/'candidate.json';ap=td/'approval.json';fp=td/'F0.json'
            d.write_new(cp,c)
            a=dict(candidate_sha256=d.sha(cp),operator='software fixture',decision_text='synthetic control only',scope='generation_and_validity_only',approved=True)
            d.write_new(ap,a)
            with patch.object(d,'environment',return_value={'wrong':'environment'}):
                with self.assertRaises(ValueError):d.issue_f0(cp,ap,fp)
            self.assertFalse(fp.exists())
            with patch.object(d,'environment',return_value=c['required_environment']):
                f=d.issue_f0(cp,ap,fp);d.validate_f0(f)
                with self.assertRaises(Exception):d.issue_f0(cp,ap,fp)
            for k,v in [('approved',False),('scope','fit'),('candidate_sha256','bad')]:
                b={**a,k:v}
                with self.assertRaises(ValueError):d.validate_approval(b,d.sha(cp))
    def test_candidate_is_not_authorization(self):
        with self.assertRaises((ValueError,KeyError)):d.validate_f0(d.candidate())
    def test_decision_partial_fabricated_and_sampler(self):
        good=dict(complete=True,full_runtime_A0_pass=True)
        for complete in (False,True):
            for runtime in (None,False,True):
                for control in (False,True):
                    x=d.decide(dict(complete=complete,full_runtime_A0_pass=runtime),good,[{'passed':control}])
                    self.assertEqual(x['required_runtime_pass'],complete and runtime is True)
                    self.assertEqual(x['sampler_pass'],control);self.assertFalse(x['stage_B_authorized'])
    def test_failed_controls_stop_before_production(self):
        f=Mock(side_effect=AssertionError('producer called'))
        with tempfile.TemporaryDirectory() as td:
            with self.assertRaisesRegex(ValueError,'sampler controls'):
                d.execute(td,small(),[BASE],provenance(),'fixture',1,1,_uniform=f,_stress=f,_calibration=lambda *a:[{'passed':False}],evidence_kind='fabricated_fixture')
        f.assert_not_called()
    def test_fabricated_collection_resume_and_binding(self):
        c=small();bases=[copy.deepcopy(BASE)];jobs=d.sw.plan(c)[:1];count=[]
        def u(b,c,m):count.append(d.ar.dataset_key(m));return producer(b,c,m)
        def s(c,j):return d.sw.produce(c,j,backend())
        with tempfile.TemporaryDirectory() as td,patch.object(d.sw,'plan',return_value=jobs):
            kw=dict(_uniform=u,_stress=s,_calibration=lambda *a:[{'passed':True}],evidence_kind='fabricated_fixture')
            a=d.execute(td,c,bases,provenance(),'fixture',1,0,**kw)
            self.assertFalse(a['collections_complete']);self.assertIsNone(a['required_validity_pass'])
            b=d.execute(td,c,bases,provenance(),'fixture',100,1,**kw)
            self.assertTrue(b['collections_complete']);self.assertFalse(b['required_validity_pass']);self.assertFalse(b['stage_B_authorized'])
            self.assertEqual(len(count),14);self.assertEqual(len(set(count)),14)
            with self.assertRaisesRegex(ValueError,'changed'):d.execute(td,c,bases,provenance(),'different',0,0,**kw)
    def test_output_scope_and_explicit_budgets(self):
        for budget in (-1,True,1.5):
            with self.assertRaises(ValueError):d.execute('unused',small(),[BASE],provenance(),'fixture',budget,0)
        with self.assertRaisesRegex(ValueError,'overlaps'):d.execute(d.ROOT/'evidence/output',small(),[BASE],provenance(),'fixture',0,0)

if __name__=='__main__':
    out=d.ROOT/('review_'+time.strftime('%Y%m%d_%H%M%S'));out.mkdir()
    suite=unittest.defaultTestLoader.loadTestsFromTestCase(DriverChecks)
    ids=[t.id() for t in suite];log=io.StringIO();start=time.monotonic()
    result=unittest.TextTestRunner(stream=log,verbosity=2).run(suite)
    text=log.getvalue();print(text);(out/'tests.txt').write_text(text)
    d.write_new(out/'RESULT.json',dict(tests_run=result.testsRun,failures=len(result.failures),errors=len(result.errors),elapsed_seconds=time.monotonic()-start,test_ids=ids,environment=d.environment(),input_sha256=d.inventory(),software_tests_only=True,scientific_generation_authorized=False,stage_B_authorized=False))
    if not result.wasSuccessful():sys.exit(1)
    d.write_new(out/'F0_CANDIDATE.json',d.candidate())
    print('Review evidence:',out);print('Candidate only. No scientific F0 issued; generation and Stage B remain blocked.')
