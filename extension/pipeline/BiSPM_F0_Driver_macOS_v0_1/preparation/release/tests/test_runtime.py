"""Runtime/stress fixtures with identity dynamics; no memory study is run."""
import copy,itertools,json,tempfile,unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch
import numpy as np
from bispm import runtime_audit as rt,stress_workflow as sw,protocol,legacy_model
from bispm.archive_io import dumps,digest
from test_archive import small
from test_implementation import BASE,C
from test_decisions import save

fault_mode=None
counter={}
bounded=legacy_model.bounded

def fake_plasticity(w,a,x,p,model):return w.copy(),np.zeros_like(w),np.zeros_like(w)
plasticity=fake_plasticity

def fake_train(w,m,target,p,model,eps,c):
    counter['train']=counter.get('train',0)+1
    bounded(w,c);bounded(m,c)
    raw=p['rho']*w[:,1-target]+eps
    if fault_mode=='preclip_nan':raw[0]=np.nan
    if fault_mode=='preclip_outside':raw[0]=100
    a=np.ones_like(w);a[:,1-target]=np.clip(raw,0,1)
    v=w.copy();po=np.zeros_like(w);de=np.zeros_like(w)
    for j in range(2):v[:,j],po[:,j],de[:,j]=plasticity(w[:,j],a[:,j],1,p,model)
    bounded(v,c);wn=bounded(v,c);mn=bounded(m,c)
    if fault_mode=='first' or (fault_mode=='isolated' and counter['train']==241):wn[0,0]=2
    if fault_mode=='interrupt':raise KeyboardInterrupt('fixture interruption')
    return wn,mn,a,po,de,np.zeros_like(w)


def fake_retention(w,m,p,model,x,eps,u,bg,c,original=0):
    bounded(w,c);bounded(m,c);v=w.copy()
    if x>0:
        a=np.clip(x*p['rho']*w[:,original]+eps,0,1)
        v[:,original],_,_=plasticity(w[:,original],a,x,p,model)
    if model=='M3b':
        for j in range(2):
            a=np.clip(c['background_input']*p['rho']*v[:,j]+bg[:,j],0,1)
            v[:,j],_,_=plasticity(v[:,j],a,c['background_input'],p,model)
    bounded(v,c);wn=bounded(v,c);mn=bounded(m,c)
    if fault_mode=='retention_match':mn[0,0]=2
    return wn,mn


def fake_probabilities(w,m,noise,c,suppress=None):
    if fault_mode=='read_mutation':w[0,0]+=.01
    q=np.full(noise.shape[:-1]+(3,),1/3)
    if fault_mode=='bad_probability':q[0,0,0]=2
    return q


def backend(fault=None):
    state={}
    return SimpleNamespace(train=rt.clone(fake_train,counter=state,fault_mode=fault),
                           retention_tick=rt.clone(fake_retention,fault_mode=fault),
                           plasticity=fake_plasticity,probabilities=rt.clone(fake_probabilities,fault_mode=fault),
                           categorical=legacy_model.categorical)


def run_fixture(model='M3',fault=None):
    c=small();a=rt.RuntimeAudit(c,backend(fault));out=a.run(BASE,model,0,0,'heterogeneous')
    return c,a,out


def provenance():return dict(source_sha256={'fixture':'0'*64},environment={'kind':'fabricated'},producer_id='identity_dynamics_fixture')


class RuntimeChecks(unittest.TestCase):
    def test_complete_schedule_all_classes_and_scoped_receipts(self):
        receipts=[]
        for model in C['models']:
            c,a,out=run_fixture(model);r=a.receipt()
            self.assertEqual(r['completed_operations'],644);self.assertTrue(r['runtime_checks_passed'])
            self.assertIsNone(r['full_runtime_A0_pass']);self.assertFalse(r['stage_B_authorized'])
            self.assertEqual(r['counts']['bounded'],2960);self.assertEqual(r['counts']['probabilities'],52)
            rt.validate_receipt(r,out,r['identity']);receipts.append(r)
        save('runtime_A0_completion_fixtures.json',receipts)

    def test_corrupt_unsaved_states_readout_and_interrupt_fail_closed(self):
        records=[]
        for fault in ('first','isolated','retention_match','preclip_nan','read_mutation','bad_probability','interrupt'):
            a=rt.RuntimeAudit(small(),backend(fault))
            with self.assertRaises((ValueError,AssertionError,KeyboardInterrupt)):a.run(BASE,'M3',0,0,'heterogeneous')
            r=a.receipt();self.assertEqual(r['status'],'failed');self.assertFalse(r['runtime_checks_passed']);self.assertIsNone(r['payload_sha256'])
            self.assertIsNot(r['full_runtime_A0_pass'],True);records.append(dict(fault=fault,receipt=r))
        save('runtime_A0_failure_fixtures.json',records)

    def test_finite_preclip_excursions_are_expected(self):
        c,a,out=run_fixture(fault='preclip_outside');r=a.receipt()
        self.assertTrue(r['runtime_checks_passed']);self.assertGreaterEqual(r['preclip_excursions'],520)
        rt.validate_receipt(r,out,r['identity'])

    def test_missing_operations_and_single_use_rejected(self):
        def short(*args):return ({},{},[])
        a=rt.RuntimeAudit(small(),backend())
        with self.assertRaises(ValueError):a.run(BASE,'M1',0,0,'homogeneous',_driver=short)
        self.assertFalse(a.receipt()['runtime_checks_passed'])
        with self.assertRaises(ValueError):a.run(BASE,'M1',0,0,'homogeneous')

    def test_instrumentation_preserves_fabricated_outputs_and_globals(self):
        c=small();before=(protocol.mo,protocol.sample_block,legacy_model.bounded,legacy_model.train)
        b=backend();reader=rt.clone(protocol.sample_block,legacy=SimpleNamespace(probabilities=b.probabilities,categorical=b.categorical))
        driver=rt.clone(protocol.generate_dataset,mo=SimpleNamespace(train=b.train,retention_tick=b.retention_tick),sample_block=reader)
        expected=driver(BASE,c,'M3b',0,0,'heterogeneous')
        a=rt.RuntimeAudit(c,backend());actual=a.run(BASE,'M3b',0,0,'heterogeneous')
        self.assertEqual(dumps(list(actual)),dumps(list(expected)))
        self.assertEqual(before,(protocol.mo,protocol.sample_block,legacy_model.bounded,legacy_model.train))

    def test_receipt_tampering_and_uniform_evidence_roundtrip(self):
        c,a,out=run_fixture();r=a.receipt();ident=r['identity']
        for field in ('phase_counts','counts','full_runtime_A0_pass','payload_sha256'):
            z=copy.deepcopy(r)
            if field in ('phase_counts','counts'):z[field][next(iter(z[field]))]-=1
            elif field=='payload_sha256':z[field]='0'*64
            else:z[field]=True
            with self.assertRaises(ValueError):rt.validate_receipt(z,out,ident)
        meta={k:v for k,v in ident.items() if k not in ('config_sha256','base_sha256')}
        with tempfile.TemporaryDirectory() as td:
            p=Path(td)/'evidence.json.gz';sw.write_runtime_evidence(p,c,BASE,meta,out,r)
            b,rr=sw.read_runtime_evidence(p,c,BASE,meta)
            self.assertEqual(dumps(b),dumps(list(out)));self.assertEqual(rr,r)
            with self.assertRaises(FileExistsError):sw.write_runtime_evidence(p,c,BASE,meta,out,r)
            p.write_bytes(b'corrupt')
            with self.assertRaises(Exception):sw.read_runtime_evidence(p,c,BASE,meta)

    def test_stress_plan_independent_corner_and_limit_oracle(self):
        jobs=sw.plan(C);self.assertEqual(len(jobs),447)
        expected_corners={'M1':16,'M2':32,'M3':64,'M3b':128,'M4':128,'M5':32,'M6':32}
        mid={k:sum(v)/2 for k,v in C['domains'].items()}
        for m,count in expected_corners.items():
            rows=[j for j in jobs if j['model']==m and j['category']=='corner'];self.assertEqual(len(rows),count)
            active=legacy_model.ACTIVE[m]
            expected={tuple(dict(mid,**dict(zip(active,v)))[k] for k in C['domains']) for v in itertools.product(*[C['domains'][k] for k in active])}
            self.assertEqual({tuple(j['base'][k] for k in C['domains']) for j in rows},expected)
        self.assertEqual(sum(j['category']=='midpoint' for j in jobs),7)
        self.assertEqual(sum(j['category'].startswith('limit_') for j in jobs),8)
        self.assertEqual(len({sw.job_key(j) for j in jobs}),447)
        save('stress_plan_fixture.json',dict(total=447,corners=expected_corners,midpoints=7,limits=[j for j in jobs if j['category'].startswith('limit_')]))

    def test_stress_limits_preserved_and_uniform_helper_not_changed(self):
        c=small();original=dumps(c)
        for j in sw.plan(c):
            if not j['category'].startswith('limit_'):continue
            p,h=sw.participants(j['base'],c,j['model'],j['vector'],0,'homogeneous');self.assertEqual(h,[])
            k=j['category'][6:];np.testing.assert_array_equal(p[k],np.full(c['participants'],j['base'][k]))
            uniform,_=protocol.participants(j['base'],c,j['model'],0,0,'homogeneous')
            self.assertFalse(np.array_equal(p[k],uniform[k]))
        self.assertEqual(dumps(c),original)
        with self.assertRaises(ValueError):sw.participants(BASE,c,'M3',0,0,'heterogeneous')

    def test_stress_coverage_denominators_and_incomplete_result(self):
        c=small();jobs=sw.plan(c);records=[]
        for j in jobs:
            records.append(dict(job=j,runtime=dict(status='complete',runtime_checks_passed=True,evidence_kind='fabricated_fixture',full_runtime_A0_pass=None),flags={'fixture':dict(flagged=bool(j['vector']%2))}))
        r=sw.coverage(c,jobs,records);self.assertTrue(r['complete']);self.assertIsNone(r['full_runtime_A0_pass'])
        for row in r['table']:
            js=[j for j in jobs if (j['model'],j['category'])==(row['model'],row['category'])]
            self.assertEqual(row['completed_vectors'],len(js));self.assertEqual(row['flags']['fixture']['flagged_vectors'],sum(j['vector']%2 for j in js))
        self.assertFalse(sw.coverage(c,jobs,records[:-1])['complete'])
        with self.assertRaises(ValueError):sw.coverage(c,jobs,records+records[:1])
        save('stress_coverage_denominator_fixture.json',r)

    def test_stress_runtime_resume_identity_and_unexpected_units(self):
        c=small();alljobs=sw.plan(c);jobs=[alljobs[0],next(j for j in alljobs if j['category']=='limit_pbg')]
        def producer(cc,j):
            payload,receipt=sw.produce(cc,j,backend())
            derived=sw.derive(cc,j,payload,receipt)
            for key,value in derived['flags'].items():
                if key.endswith(('nonmonotonic_target','both_weights_saturated')):
                    self.assertEqual(value['mean'],0);self.assertFalse(value['flagged'])
            return payload,receipt
        with tempfile.TemporaryDirectory() as td,patch('bispm.stress_workflow.plan',return_value=jobs):
            root=Path(td)/'stress';r=sw.run(root,c,provenance(),producer,max_new=1);self.assertFalse(r['complete'])
            r=sw.run(root,c,provenance(),producer);self.assertTrue(r['complete']);self.assertEqual(r['reused'],1)
            self.assertIsNone(r['full_runtime_A0_pass']);save('stress_resume_fixture.json',r)
            def forbidden(*args):raise AssertionError('committed stress regenerated')
            self.assertEqual(sw.run(root,c,provenance(),forbidden)['reused'],2)
            altered=provenance();altered['environment']['kind']='changed'
            with self.assertRaises(ValueError):sw.run(root,c,altered,producer)
            (root/'units'/'unexpected').write_text('x')
            with self.assertRaises(ValueError):sw.run(root,c,provenance(),producer)

    def test_stress_failure_never_publishes_complete_unit(self):
        c=small();jobs=sw.plan(c)[:1]
        def failing(cc,j):return sw.produce(cc,j,backend('isolated'))
        with tempfile.TemporaryDirectory() as td,patch('bispm.stress_workflow.plan',return_value=jobs):
            root=Path(td)/'stress'
            with self.assertRaises(ValueError):sw.run(root,c,provenance(),failing)
            self.assertFalse(list((root/'units').glob('*.json.gz')))
            from bispm.archive_io import loads
            failures=list(root.glob('FAILURE_*.json'));self.assertEqual(len(failures),1)
            failed=loads(failures[0].read_bytes());self.assertFalse(failed['full_runtime_A0_pass']);self.assertEqual(failed['runtime']['status'],'failed')
            report=sw.run(root,c,provenance(),failing,max_new=0)
            self.assertFalse(report['complete']);self.assertIsNone(report['full_runtime_A0_pass']);self.assertEqual(report['recorded_failure_attempts'],1)

    def test_stress_and_uniform_stream_namespaces_are_separate(self):
        a=protocol.stream(C['master_seed'],'M3',0,'homogeneous',0,0,'B','first','activation').random(8)
        b=protocol.stream(C['master_seed'],sw.NAMESPACE,'M3',0,'homogeneous',0,0,'B','first','activation').random(8)
        self.assertFalse(np.array_equal(a,b));self.assertEqual(len(rt.schedule()),644)
        c=small();j=copy.deepcopy(sw.plan(c)[0]);j['category']='uniform'
        with self.assertRaises(ValueError):sw.validate_job(c,j)

    def test_observer_single_event_arithmetic_against_unchanged_core(self):
        c=small();n=c['participants'];p={k:np.full(n,v) for k,v in BASE.items()}
        w=np.full((n,2),.6);m=np.full((n,2),.8);eps=np.full(n,.3)
        for model in c['models']:
            a=rt.RuntimeAudit(c)
            bound=rt.clone(legacy_model.train,np=rt._Numpy(a.clip),bounded=a.bounded,plasticity=a.plasticity)
            expected=legacy_model.train(w,m,0,p,model,eps,c)
            got=a._train(bound,w,m,0,p,model,eps,c)
            for x,y in zip(got,expected):np.testing.assert_array_equal(x,y)
            a=rt.RuntimeAudit(c);a.expected=[dict(kind='retention',target=0,direction='B',phase='similar')]
            bound=rt.clone(legacy_model.retention_tick,np=rt._Numpy(a.clip),bounded=a.bounded,plasticity=a.plasticity)
            u=np.zeros(n);bg=np.full((n,2),.5)
            expected=legacy_model.retention_tick(w,m,p,model,c['similar_input'],eps,u,bg,c,original=0)
            got=a._retention(bound,w,m,p,model,c['similar_input'],eps,u,bg,c,original=0)
            for x,y in zip(got,expected):np.testing.assert_array_equal(x,y)
            self.assertFalse(a.receipt()['runtime_checks_passed'])
