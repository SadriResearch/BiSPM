"""Uniform integration fixtures only; identity dynamics, no scientific model run."""
import copy,io,json,subprocess,sys,tempfile,unittest,zipfile
from pathlib import Path
from unittest.mock import patch
import numpy as np
from bispm import uniform_runtime as ur,archive_io as ar,runtime_audit as rt
from test_archive import small,provenance
from test_implementation import BASE
from test_runtime import backend
from test_decisions import save

ROOT=Path(__file__).resolve().parents[1]
K='fabricated_fixture'

def producer(base,c,meta):
    a=rt.RuntimeAudit(c,backend())
    out=a.run(base,meta['model'],meta['base_draw'],meta['repeat'],meta['mode'])
    return out,a.receipt()


class UniformRuntimeChecks(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.c=small();cls.bases=[copy.deepcopy(BASE)];cls.cache={}
        for m in ar.plan(cls.c):cls.cache[ar.dataset_key(m)]=producer(BASE,cls.c,m)
    def cached(self,b,c,m):return copy.deepcopy(self.cache[ar.dataset_key(m)])
    def setup_unit(self,td):
        c=self.c;m=ar.plan(c)[0];payload,receipt=self.cached(BASE,c,m)
        bh=ar.digest(ar.dumps(ur.binding(c,self.bases,provenance(),K)));p=Path(td)/'unit.zip'
        ur.write_unit(p,payload,receipt,c,BASE,m,bh,K)
        return p,payload,receipt,m,bh

    def test_complete_collection_matches_legacy_reference_and_regions(self):
        c=self.c
        with tempfile.TemporaryDirectory() as td:
            a=Path(td)/'new';b=Path(td)/'old'
            r=ur.run_units(a,c,self.bases,provenance(),self.cached,evidence_kind=K)
            self.assertTrue(r['complete']);self.assertIsNone(r['full_runtime_A0_pass'])
            ar.run_units(b,c,self.bases,provenance(),lambda x,y,z:self.cached(x,y,z)[0])
            got=ur.collect_complete(a,c,self.bases,provenance(),evidence_kind=K);old=ar.collect_complete(b,c,self.bases,provenance())
            self.assertEqual(ar.dumps(got['reference']),ar.dumps(old['reference']))
            self.assertEqual(ar.dumps(got['indexed_vector_fractions']),ar.dumps(old['indexed_vector_fractions']))
            self.assertEqual(got['validated_receipts'],14);self.assertEqual(got['completed_operations'],14*644)
            self.assertEqual(got['observer_counts']['bounded'],14*2960)
            self.assertEqual(got['observer_counts']['activity_clip'],12*568+2*712)
            self.assertIsNone(got['full_runtime_A0_pass']);self.assertFalse(got['stage_B_authorized'])
            save('uniform_runtime_collection_fixture.json',got)

    def test_partial_extra_identity_and_fabricated_claim_rejected(self):
        with tempfile.TemporaryDirectory() as td:
            r=ur.run_units(td,self.c,self.bases,provenance(),self.cached,evidence_kind=K,max_new=2)
            self.assertEqual(r['missing'],12)
            with self.assertRaises(ValueError):ur.collect_complete(td,self.c,self.bases,provenance(),evidence_kind=K)
            with self.assertRaises(ValueError):ur.collect_complete(td,self.c,self.bases,provenance(),evidence_kind='instrumented_runtime')
            altered=provenance();altered['producer_id']='changed'
            with self.assertRaises(ValueError):ur.run_units(td,self.c,self.bases,altered,self.cached,evidence_kind=K)
            (Path(td)/'units'/'unexpected.zip').write_bytes(b'bad')
            with self.assertRaises(ValueError):ur.run_units(td,self.c,self.bases,provenance(),self.cached,evidence_kind=K)
        with tempfile.TemporaryDirectory() as td:
            with self.assertRaises(ValueError):ur.run_units(td,self.c,self.bases,provenance(),self.cached,evidence_kind='instrumented_runtime',max_new=1)
            self.assertFalse(list((Path(td)/'units').glob('*.zip')))

    def test_receipt_and_payload_tampering_rejected_even_rehashed(self):
        with tempfile.TemporaryDirectory() as td:
            p,payload,receipt,m,bh=self.setup_unit(td)
            with zipfile.ZipFile(p) as z:original={n:z.read(n) for n in z.namelist()}
            for fault in ['missing','incomplete','identity','payload','kind','hash','duplicate']:
                parts=copy.deepcopy(original);rr=copy.deepcopy(receipt)
                if fault=='missing':del parts['runtime.json']
                elif fault=='duplicate':
                    stream=io.BytesIO()
                    with zipfile.ZipFile(stream,'w') as z:
                        for n,v in parts.items():z.writestr(n,v)
                        z.writestr('extra',b'x')
                    p.write_bytes(stream.getvalue())
                else:
                    if fault=='incomplete':rr['completed_operations']=643
                    if fault=='identity':rr['identity']['repeat']=1
                    if fault=='payload':rr['payload_sha256']='0'*64
                    if fault=='kind':rr['evidence_kind']='instrumented_runtime';rr['full_runtime_A0_pass']=True
                    parts['runtime.json']=ar.dumps(rr)
                    mm=ar.loads(parts['MANIFEST.json']);mm['sha256']['runtime.json']=ar.digest(parts['runtime.json'])
                    parts['MANIFEST.json']=ar.dumps(mm)
                    if fault=='hash':parts['runtime.json']+=b'corrupt'
                if fault!='duplicate':p.write_bytes(ur._zip(parts))
                with self.assertRaises((ValueError,KeyError)):ur.read_unit(p,self.c,BASE,m,bh,K)
            save('uniform_runtime_rejection_fixture.json',{'faults':7,'rehashed_receipts_still_checked':True,'scientific_claim_generated':False})

    def test_atomic_failure_replays_only_uncommitted_unit(self):
        with tempfile.TemporaryDirectory() as td:
            ur.run_units(td,self.c,self.bases,provenance(),self.cached,evidence_kind=K,max_new=1)
            first=next((Path(td)/'units').glob('*.zip'));before=first.read_bytes()
            original=ar._commit
            def interrupt(path,data):
                if str(path).endswith('.zip') and Path(path).parent.name=='units':raise KeyboardInterrupt('before outer commit')
                return original(path,data)
            with patch('bispm.archive_io._commit',side_effect=interrupt):
                with self.assertRaises(KeyboardInterrupt):ur.run_units(td,self.c,self.bases,provenance(),self.cached,evidence_kind=K,max_new=1)
            self.assertEqual(len(list((Path(td)/'units').glob('*.zip'))),1)
            calls=[]
            def tracked(b,c,m):calls.append(ar.dataset_key(m));return self.cached(b,c,m)
            r=ur.run_units(td,self.c,self.bases,provenance(),tracked,evidence_kind=K)
            self.assertEqual(len(calls),13);self.assertEqual(r['recorded_failure_attempts'],1);self.assertEqual(first.read_bytes(),before)
            self.assertTrue(r['complete']);save('uniform_runtime_failure_replay_fixture.json',r)

    def test_separate_process_resume_bytes_match_uninterrupted(self):
        with tempfile.TemporaryDirectory() as td:
            a=Path(td)/'full';b=Path(td)/'resume'
            ur.run_units(a,self.c,self.bases,provenance(),self.cached,evidence_kind=K)
            ur.run_units(b,self.c,self.bases,provenance(),self.cached,evidence_kind=K,max_new=3)
            code="""import sys
sys.path.insert(0,sys.argv[1]);sys.path.insert(0,sys.argv[1]+'/tests')
from test_uniform_runtime import *
ur.run_units(sys.argv[2],small(),[BASE],provenance(),producer,evidence_kind=K)
"""
            subprocess.run([sys.executable,'-c',code,str(ROOT),str(b)],check=True,capture_output=True)
            af={str(p.relative_to(a)):p.read_bytes() for p in a.rglob('*') if p.is_file()};bf={str(p.relative_to(b)):p.read_bytes() for p in b.rglob('*') if p.is_file()}
            self.assertEqual(af,bf);self.assertEqual(len(af),15)
            save('uniform_runtime_resume_fixture.json',dict(equal_files=15,units=14,paused_after=3,evidence_kind=K,stage_B_authorized=False))

    def test_behavioral_accessor_exports_only_existing_features(self):
        with tempfile.TemporaryDirectory() as td:
            p,payload,receipt,m,bh=self.setup_unit(td)
            meta,features=ur.behavioral_features(p,self.c,BASE,m,bh,K)
            self.assertEqual(meta,m);expected=ar.build_sets(payload[0],self.c['participants'])
            self.assertEqual(set(features),set(expected))
            for k in expected:np.testing.assert_array_equal(features[k],expected[k])
            with self.assertRaises(FileExistsError):ur.write_unit(p,payload,receipt,self.c,BASE,m,bh,K)
            with patch('bispm.uniform_runtime.check_receipt',side_effect=ValueError('invalid')):
                with self.assertRaises(ValueError):ur.behavioral_features(p,self.c,BASE,m,bh,K)

    def test_multirepeat_coverage_keeps_repeat_zero_reference(self):
        c=small();c['repeats']=2
        with tempfile.TemporaryDirectory() as td:
            ur.run_units(td,c,self.bases,provenance(),producer,evidence_kind=K)
            result=ur.collect_complete(td,c,self.bases,provenance(),evidence_kind=K)
            self.assertEqual(result['validated_receipts'],28);self.assertEqual(result['completed_operations'],28*644)
            last=Path(td)/'units'/(ar.dataset_key(ar.plan(c)[-1])+'.zip');last.unlink()
            with self.assertRaises(ValueError):ur.collect_complete(td,c,self.bases,provenance(),evidence_kind=K)
            save('uniform_runtime_multirepeat_fixture.json',dict(units=28,operations=28*644,missing_last_repeat_rejected=True))

    def test_collection_and_features_never_generate_or_fit(self):
        with tempfile.TemporaryDirectory() as td:
            ur.run_units(td,self.c,self.bases,provenance(),self.cached,evidence_kind=K)
            with patch('bispm.protocol.generate_dataset',side_effect=AssertionError('simulation forbidden')),patch('bispm.runtime_audit.RuntimeAudit.run',side_effect=AssertionError('runtime forbidden')),patch('bispm.evaluation.evaluate',side_effect=AssertionError('fit forbidden')):
                r=ur.collect_complete(td,self.c,self.bases,provenance(),evidence_kind=K)
                self.assertIsNone(r['full_runtime_A0_pass'])
