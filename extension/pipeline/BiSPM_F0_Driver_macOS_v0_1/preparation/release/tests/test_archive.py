"""Archive and reference integration on fabricated observations only."""
import copy
import importlib.util
import io
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest
from unittest.mock import patch
import zipfile
import numpy as np
from bispm import archive_io as ar
from bispm.reconciliation import reconcile_reference, select_a3_reference, derive_saved_dataset
from bispm.acquisition import validate_reference_rows
from bispm.features import build_sets
from bispm.rng import stream
from test_implementation import C, BASE
from test_decisions import refs, config, save

ROOT=Path(__file__).resolve().parents[1]


def small(**kw):
    return config(base_draws=1, repeats=1, participants=2, bootstrap_resamples=20, **kw)


def provenance():
    return {'sha256': {'fabricated_fixture': '0'*64},
            'environment': {'kind': 'fabricated software fixture'},
            'producer_id': 'tests.test_archive.fabricated'}


def fabricated(base,c,meta):
    """Hand-constructed bounded trajectories; no call to a memory simulator."""
    n=c['participants'];p={k:np.full(n,v) for k,v in base.items()};b={};l={}
    for target,d in enumerate('BC'):
        r=stream(c['master_seed'],'fabricated_archive',meta['model'],meta['mode'],meta['base_draw'],meta['repeat'],d)
        b[d]={name:r.multinomial(20,[.72,.2,.08],size=(n,blocks)).astype(np.int64)
              for name,blocks in [('endpoints',5),('naive',10),('relearn',10)]}
        def trace(start,events,offset,competitor):
            w=np.array(start,copy=True);out=[]
            for j in range(events):
                before=dict(weights=w.copy(),matches=np.ones((n,2)),events=offset+j,ticks=0)
                # Fabricated increments illustrate records; not fitted dynamics.
                change=np.zeros((n,2));change[:,competitor]=.0001
                pot=np.zeros_like(w);dep=np.zeros_like(w);extra=np.zeros_like(w)
                if meta['model'] in ('M3','M3b','M4'):
                    dep=change;w=w-change
                else:
                    pot=change;w=w+change
                a=np.ones_like(w);a[:,competitor]=.5
                after=dict(weights=w.copy(),matches=np.ones((n,2)),events=offset+j+1,ticks=0)
                out.append(dict(before=before,after=after,activity=a,potentiation=pot,depression=dep,extra_change=extra))
            return out
        inter=trace(np.full((n,2),.6),20,20,target)
        checkpoint=inter[-1]['after']['weights']
        relearn=trace(checkpoint,100,40,1-target)
        naive=trace(np.full((n,2),c['initial_weight']),100,0,1-target)
        retention={}
        for cond in ['none','similar','dissimilar']:
            retention[cond]=[dict(foreground_eligible=np.full(n,cond!='none'),background_eligible=np.zeros(n,bool),
                                  weights_before=checkpoint.copy(),weights_after=checkpoint.copy()) for _ in range(12)]
        l[d]=dict(parameters=copy.deepcopy(p),interference=inter,relearn=relearn,naive=naive,retention=retention,
                  isolated_counts=np.tile([18,1,1],(n,1)).astype(np.int64))
    h=[dict(parameter=k,mean=float(v.mean()),realized_cv=float(v.std(ddof=1)/v.mean()),lower_clip_fraction=0.,upper_clip_fraction=0.) for k,v in p.items()]
    return b,l,h


def record(c,model='M3'):
    meta=dict(model=model,mode='heterogeneous',base_draw=0,repeat=0)
    b,l,h=fabricated(BASE,c,meta)
    return dict(metadata=meta,base=copy.deepcopy(BASE),behavior=b,latent=l,heterogeneity=h)


def rewrite(path,mutator):
    with zipfile.ZipFile(path) as z:parts={k:z.read(k) for k in z.namelist()}
    mutator(parts)
    with zipfile.ZipFile(path,'w') as z:
        for k,v in parts.items():z.writestr(k,v)


def archived_study():
    # Load the preserved reference without execute(), patch only its model import.
    from bispm import legacy_model
    spec=importlib.util.spec_from_file_location('reference_study',ROOT/'archive/study.py')
    module=importlib.util.module_from_spec(spec)
    with patch.dict(sys.modules,{'model':legacy_model}):spec.loader.exec_module(module)
    return module


class ArchiveChecks(unittest.TestCase):
    def test_a3_nonconstant_reference_against_archived_bootstrap(self):
        c=config();rows=refs(c)
        for i,r in enumerate(rows):r['mean']=((i*13)% (c['participants']+1))/c['participants']
        checked=validate_reference_rows(c,rows);got=reconcile_reference(c,rows)
        with tempfile.TemporaryDirectory() as td:
            rr,ss=archived_study().bootstrap_report(c,checked,Path(td))
        normalized=[{('passed' if k=='pass' else k):v for k,v in r.items()} for r in rr]
        spread=[{('passed' if k=='pass' else k):v for k,v in r.items()} for r in ss]
        self.assertEqual(got['legacy_reference']['reference_results'],normalized)
        self.assertEqual(got['legacy_reference']['reference_spread'],spread)
        self.assertEqual(len(got['A3_reference']['cells']),24)
        self.assertEqual(got['A3_reference']['passed'],all(r['pass'] for r in rr if r['metric']=='selective_episode'))
        self.assertFalse(got['A3_reference']['current_eligibility_gate'])
        save('A0_A3_reference_reconciliation_fixture.json',got)

    def test_a3_selection_boundaries_missing_duplicates_and_repeat_scope(self):
        c=config();rows=refs(c);out=reconcile_reference(c,rows)
        self.assertEqual(out,reconcile_reference(c,rows+[dict(r,repeat=1,mean=0) for r in rows]))
        r=out['legacy_reference']
        for x in r['reference_results']:
            if x['metric']=='selective_episode':x['lower_one_sided_95']=.05;x['passed']=False
        self.assertTrue(select_a3_reference(c,r)['passed'])
        bad=copy.deepcopy(r);entry=next(x for x in bad['reference_results'] if x['metric']=='selective_episode');entry['lower_one_sided_95']=np.nextafter(.05,0)
        self.assertFalse(select_a3_reference(c,bad)['passed'])
        for kind in ['missing','duplicate','phase','nan','count']:
            bad=copy.deepcopy(r);a=next(x for x in bad['reference_results'] if x['metric']=='selective_episode')
            if kind=='missing':bad['reference_results'].remove(a)
            elif kind=='duplicate':bad['reference_results'].append(a)
            elif kind=='phase':a['phase']='best_window'
            elif kind=='nan':a['lower_one_sided_95']=float('nan')
            else:a['vectors']-=1
            with self.assertRaises(ValueError):select_a3_reference(c,bad)

    def test_a0_saved_scope_budget_and_corrupt_states_counts(self):
        c=small();r=record(c);args=lambda x:(x['behavior'],x['latent'],x['base'],c,x['metadata'])
        out=derive_saved_dataset(*args(r));a=out['A0_saved']
        self.assertTrue(a['saved_fields_passed']);self.assertIsNone(a['full_runtime_A0_pass'])
        self.assertEqual(a['categorical_responses'],1040*c['participants'])
        self.assertEqual(a['participant_training_events'],440*c['participants'])
        self.assertEqual(a['participant_retention_ticks'],72*c['participants'])
        for kind in ['weights','matches','activity','counts','extra','counter','retention','fresh','naive_short']:
            z=copy.deepcopy(r);t=z['latent']['B']['naive'][0]
            if kind in ('weights','matches'):t['before'][kind][0,0]=2
            elif kind=='activity':t['activity'][0,0]=np.nan
            elif kind=='counts':z['behavior']['C']['relearn'][0,0,0]+=1
            elif kind=='extra':t['extra_change'][0,0]=.1
            elif kind=='counter':t['after']['events']=2
            elif kind=='retention':z['latent']['C']['retention']['none'][0]['weights_before'][0,0]=.2
            elif kind=='fresh':t['before']['weights'][0,0]=.1
            else:z['latent']['C']['naive'].pop()
            with self.assertRaises(ValueError):derive_saved_dataset(*args(z))
        save('A0_saved_scope_fixture.json',a)

    def test_original_full_phase_adapter_against_archived_group_rows(self):
        c=small();r=record(c);l=r['latent'];b=r['behavior']
        for d in 'BC':
            target='BC'.index(d)
            for t in l[d]['interference']:t['activity'][0,target]=.9
            for t in l[d]['relearn']:t['activity'][1,1-target]=.1
        got=derive_saved_dataset(b,l,BASE,c,r['metadata'])['reference_rows']
        old=archived_study()
        for target,d in enumerate('BC'):
            inter=l[d]['interference'];rel=l[d]['relearn'];n=c['participants']
            activity=np.concatenate([np.zeros((n,20,2)),np.stack([t['activity'] for t in inter+rel],1)],1)
            dep=np.concatenate([np.zeros((n,20,2)),np.stack([t['depression'] for t in inter+rel],1)],1)
            w=np.concatenate([np.repeat(inter[0]['before']['weights'][:,None,:],21,axis=1),np.stack([t['after']['weights'] for t in inter+rel],1)],1)
            legacy_b=dict(target=target,counts=b[d]['relearn'][:,:,[0,1,2] if target==0 else [1,0,2]],censored=np.ones(n,int),restricted_time=np.full(n,100))
            legacy_d=dict(activity=activity,depression=dep,weights=w,matches=np.ones_like(w),probabilities=np.full((n,10,20,3),1/3))
            old_rows=old.group_rows(legacy_b,legacy_d,l[d]['parameters'],c,'M3','relearn_'+d,dict(model='M3',category='uniform',vector=0,mode=1))
            for phase in ['interference','relearning']:
                actual=next(x['mean'] for x in got if x['arm']=='relearn_'+d and x['phase']==phase)
                expected=next(x['mean'] for x in old_rows if x['metric']=='selective_episode' and x['phase']==phase)
                self.assertEqual(actual,expected)

    def test_lossless_codec_and_rng_continuation(self):
        g=stream(14,'state');g.normal(size=13)
        value={'f64':np.array([np.nextafter(.1,1),-0.0]),'f32':np.array([.1],np.float32),
               'i':np.array([[1,2]],np.int16),'b':np.array([True,False]),'empty':np.zeros((0,2)),'scalar_array':np.array(.3),
               'null':None,'conditional':{'denominator':0,'value':None},'rng':g.bit_generator.state}
        saved=ar.dumps(value);out=ar.loads(saved);self.assertEqual(ar.dumps(out),saved)
        for k in ('f64','f32','i','b','empty','scalar_array'):self.assertEqual(out[k].dtype,value[k].dtype);np.testing.assert_array_equal(out[k],value[k])
        restored=np.random.Generator(np.random.PCG64());restored.bit_generator.state=out['rng']
        np.testing.assert_array_equal(restored.random(100),g.random(100))
        for x in [float('nan'),np.array([np.inf]),np.array([object()],object)]:
            with self.assertRaises(ValueError):ar.dumps(x)
        with self.assertRaises(ValueError):ar.loads(b'{"type":"scalar","type":"scalar","value":1}')

    def test_roundtrip_behavior_latent_derived_and_whitelist(self):
        c=small();r=record(c)
        with tempfile.TemporaryDirectory(prefix='BiSPM archive with spaces ') as td:
            p=Path(td)/'unit.zip';ar.write_unit(p,r,c,'a'*64)
            out=ar.read_unit(p,c,'a'*64,r['metadata'])
            for k in r:self.assertEqual(ar.dumps(out[k]),ar.dumps(r[k]))
            meta,x=ar.behavioral_features(p,c,'a'*64,r['metadata'])
            self.assertEqual(meta,r['metadata'])
            for k,v in build_sets(r['behavior'],c['participants']).items():np.testing.assert_array_equal(x[k],v)
            with self.assertRaises(FileExistsError):ar.write_unit(p,r,c,'a'*64)
            z=copy.deepcopy(r);z['behavior']['B']['weights']=np.ones((2,2))
            with self.assertRaises(ValueError):ar.write_unit(Path(td)/'bad.zip',z,c,'a'*64)
            z=copy.deepcopy(r);z['heterogeneity'][0]['mean']+=.1
            with self.assertRaises(ValueError):ar.write_unit(Path(td)/'bad.zip',z,c,'a'*64)

    def test_archive_corruption_wrong_identity_and_derived_rejection(self):
        c=small();r=record(c)
        with tempfile.TemporaryDirectory() as td:
            p=Path(td)/'unit.zip';ar.write_unit(p,r,c,'a'*64);original=p.read_bytes()
            with self.assertRaises(ValueError):ar.read_unit(p,c,'b'*64)
            with self.assertRaises(ValueError):ar.read_unit(p,c,'a'*64,dict(r['metadata'],model='M2'))
            rewrite(p,lambda parts:parts.__setitem__('behavior.json',b'bad'))
            with self.assertRaises(ValueError):ar.read_unit(p,c,'a'*64)
            p.write_bytes(original)
            def mutate(parts):
                derived=ar.loads(parts['derived.json']);derived['crossing']['B']['relearn']['Y'][0]=20
                derived['crossing']['B']['relearn']['delta'][0]=2
                parts['derived.json']=ar.dumps(derived);m=ar.loads(parts['MANIFEST.json']);m['sha256']['derived.json']=ar.digest(parts['derived.json']);parts['MANIFEST.json']=ar.dumps(m)
            rewrite(p,mutate)
            with self.assertRaises(ValueError):ar.read_unit(p,c,'a'*64)
            p.write_bytes(original);rewrite(p,lambda parts:parts.__setitem__('../escape',b'x'))
            with self.assertRaises(ValueError):ar.read_unit(p,c,'a'*64)

    def test_partial_archive_cannot_adjudicate_and_identity_is_bound(self):
        c=small();bases=[BASE];pr=provenance()
        with tempfile.TemporaryDirectory() as td:
            root=Path(td)/'archive';out=ar.run_units(root,c,bases,pr,fabricated,max_new=1)
            self.assertFalse(out['complete']);self.assertEqual(out['missing'],13)
            with self.assertRaises(ValueError):ar.collect_complete(root,c,bases,pr)
            for kind in ['config','base','environment','source']:
                cc=copy.deepcopy(c);bb=copy.deepcopy(bases);pp=copy.deepcopy(pr)
                if kind=='config':cc['gain']+=.1
                elif kind=='base':bb[0]['rho']+=.001
                elif kind=='environment':pp['environment']['kind']='changed'
                else:pp['sha256']['fabricated_fixture']='1'*64
                with self.assertRaises(ValueError):ar.run_units(root,cc,bb,pp,fabricated,max_new=0)
            unit=next((root/'units').glob('*.zip'));unit.write_bytes(b'broken')
            with self.assertRaises(zipfile.BadZipFile):ar.run_units(root,c,bases,pr,fabricated,max_new=0)

    def test_atomic_interruption_replays_only_uncommitted_units(self):
        c=small();pr=provenance();called=[]
        def producer(base,cc,m):called.append(ar.dataset_key(m));return fabricated(base,cc,m)
        with tempfile.TemporaryDirectory() as td:
            root=Path(td)/'resumed';real=ar._commit;hit=[False]
            def crash(path,data):
                if str(path).endswith('.zip') and not hit[0]:hit[0]=True;raise RuntimeError('injected before publication')
                return real(path,data)
            with patch('bispm.archive_io._commit',side_effect=crash):
                with self.assertRaises(RuntimeError):ar.run_units(root,c,[BASE],pr,producer,max_new=1)
            self.assertFalse(list((root/'units').glob('*.zip')))
            first=ar.run_units(root,c,[BASE],pr,producer,max_new=1);self.assertEqual(first['created'],1)
            self.assertEqual(called[0],called[1])
            final=ar.run_units(root,c,[BASE],pr,producer);self.assertTrue(final['complete']);self.assertEqual(final['reused'],1)
            def forbidden(*args):raise AssertionError('committed unit was regenerated')
            again=ar.run_units(root,c,[BASE],pr,forbidden);self.assertEqual(again['reused'],14)

    def test_separate_process_resume_matches_uninterrupted_bytes(self):
        c=small();pr=provenance()
        with tempfile.TemporaryDirectory() as td:
            a=Path(td)/'full';b=Path(td)/'resumed'
            ar.run_units(a,c,[BASE],pr,fabricated)
            ar.run_units(b,c,[BASE],pr,fabricated,max_new=3)
            code="import sys;sys.path.insert(0,'tests');from test_archive import *;ar.run_units(sys.argv[1],small(),[BASE],provenance(),fabricated)"
            subprocess.run([sys.executable,'-c',code,str(b)],cwd=ROOT,check=True,capture_output=True)
            af={str(p.relative_to(a)):ar.digest(p.read_bytes()) for p in a.rglob('*') if p.is_file()}
            bf={str(p.relative_to(b)):ar.digest(p.read_bytes()) for p in b.rglob('*') if p.is_file()}
            self.assertEqual(af,bf)
            summary=ar.collect_complete(a,c,[BASE],pr)
            self.assertEqual(summary,ar.collect_complete(b,c,[BASE],pr))
            self.assertEqual(summary['expected_units'],14);self.assertEqual(len(summary['indexed_vector_fractions']),196)
            self.assertIsNone(summary['full_runtime_A0_pass']);self.assertFalse(summary['stage_B_authorized'])
            save('archive_resume_fixture.json',dict(byte_identical=True,files=len(af),summary=summary))

    def test_collection_full_group_repeat_keys_and_extra_unit_rejection(self):
        c=small();pr=provenance()
        with tempfile.TemporaryDirectory() as td:
            root=Path(td)/'a';ar.run_units(root,c,[BASE],pr,fabricated)
            (root/'units'/'unexpected.zip').write_bytes(b'not a planned unit')
            with self.assertRaises(ValueError):ar.collect_complete(root,c,[BASE],pr)
            with self.assertRaises(ValueError):ar.run_units(root,c,[BASE],pr,fabricated)

    def test_orchestration_never_calls_simulator_or_classifier(self):
        c=small();pr=provenance()
        with tempfile.TemporaryDirectory() as td, patch('bispm.protocol.generate_dataset',side_effect=AssertionError('scientific generation')), patch('bispm.evaluation.evaluate',side_effect=AssertionError('scientific fit')):
            root=Path(td)/'a';ar.run_units(root,c,[BASE],pr,fabricated)
            out=ar.collect_complete(root,c,[BASE],pr)
            self.assertFalse(out['stage_B_authorized']);self.assertTrue(out['saved_fields_passed'])

    def test_production_protocol_to_archive_with_dynamics_doubles(self):
        from bispm import protocol
        c=small()
        def train(w,m,target,p,model,eps,cc):
            a=np.ones_like(w);a[:,1-target]=.5
            return w.copy(),m.copy(),a,np.zeros_like(w),np.zeros_like(w),np.zeros_like(w)
        def retention(w,m,*args,**kw):return w.copy(),m.copy()
        def read(state,cc,*args,**kw):return np.tile([18,1,1],(cc['participants'],1)).astype(np.int64)
        with tempfile.TemporaryDirectory() as td, patch.object(protocol.mo,'train',side_effect=train), patch.object(protocol.mo,'retention_tick',side_effect=retention), patch.object(protocol,'sample_block',side_effect=read):
            for model in c['models']:
                meta=dict(model=model,mode='heterogeneous',base_draw=0,repeat=0)
                b,l,h=protocol.generate_dataset(BASE,c,model,0,0,'heterogeneous')
                r=dict(behavior=b,latent=l,heterogeneity=h,base=BASE,metadata=meta)
                path=Path(td)/(model+'.zip');ar.write_unit(path,r,c,'e'*64)
                loaded=ar.read_unit(path,c,'e'*64,meta)
                self.assertEqual(loaded['derived']['A0_saved']['categorical_responses'],1040*c['participants'])
                for name,value in build_sets(b,c['participants']).items():
                    np.testing.assert_array_equal(ar.behavioral_features(path,c,'e'*64,meta)[1][name],value)

    def test_multidraw_multirepeat_collection_keeps_canonical_layout(self):
        c=dict(small(),base_draws=2,repeats=2);bases=[BASE,dict(BASE,rho=BASE['rho']+.001)];pr=provenance()
        with tempfile.TemporaryDirectory() as td:
            root=Path(td)/'a';out=ar.run_units(root,c,bases,pr,fabricated)
            self.assertEqual(out['expected'],56)
            got=ar.collect_complete(root,c,bases,pr)
            self.assertEqual(len(got['indexed_vector_fractions']),392)
            self.assertEqual(len(got['reference']['legacy_reference']['reference_results']),108)
            self.assertTrue(all(x['vectors']==2 for x in got['reference']['legacy_reference']['reference_results']))
            unit=root/'units'/(ar.dataset_key(ar.plan(c)[-1])+'.zip');unit.unlink()
            with self.assertRaises(ValueError):ar.collect_complete(root,c,bases,pr)
            save('archive_multirepeat_fixture.json',dict(expected_units=56,indexed_vector_rows=392,reference_cells=108,reference_repeat=0,missing_last_repeat_rejected=True))
