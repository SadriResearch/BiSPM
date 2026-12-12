import unittest,json,copy,itertools,tempfile
from pathlib import Path
from unittest.mock import patch
import numpy as np
from bispm import legacy_model as mo
from bispm.measurement import *
from bispm.features import build_sets,DIMS
from bispm.protocol import fresh,generate_dataset
from bispm.rng import stream,base_draws,participants
from bispm.diagnostics import window,legacy_degenerate
from bispm.evaluation import fold_map,probabilities,row_loss,bootstrap,gate,evaluate
from bispm.provenance import sha,verify
ROOT=Path(__file__).resolve().parents[1];C=json.loads((ROOT/'config.json').read_text())
BASE={k:sum(v)/2 for k,v in C['domains'].items()}
def params(n=2):return {k:np.full(n,v) for k,v in BASE.items()}
def fixture(n=2):
    a=np.zeros((n,10,3),int);a[...,0]=16;a[...,1]=4;e=np.zeros((n,5,3),int);e[...,0]=12;e[...,1]=8
    return {d:dict(endpoints=e.copy(),naive=a.copy(),relearn=a.copy()) for d in ['B','C']}
class Checks(unittest.TestCase):
 def test_source_identity(self):self.assertEqual(sha(ROOT/'bispm/legacy_model.py'),sha(ROOT/'archive/model.py'))
 def test_single_event_role_exchange(self):
    p=params();w=np.array([[.2,.7],[.4,.9]]);m=np.array([[.5,1],[1,.8]])
    for model in C['models']:
     left=mo.train(w,m,0,p,model,np.array([.01,-.02]),C);right=mo.train(w[:,::-1],m[:,::-1],1,p,model,np.array([.01,-.02]),C)
     for a,b in zip(left,right):np.testing.assert_allclose(a,b[:,::-1],atol=1e-15)
 def test_single_event_arithmetic(self):
    p=params();w=np.full((2,2),.5);m=np.ones_like(w);p['rho'][:]=.64
    for model in C['models']:
     result=mo.train(w,m,0,p,model,np.zeros(2),C);v=np.array([[.5625,.5]]*2)
     if model in mo.LTD:v[:,1]-=.085*.5
     if model in ['M2','M4']:v*=1-.016
     if model=='M5':v*=np.minimum(1,1.3/v.sum(1))[:,None]
     np.testing.assert_allclose(result[0],v)
    result=mo.train(w,m,0,p,'M6',np.zeros(2),C);np.testing.assert_allclose(result[1],[[1,.84],[1,.84]])
 def test_bounds_and_clipping(self):
    p=params();w=np.full((2,2),.5);m=np.ones_like(w)
    a=mo.train(w,m,0,p,'M3',np.array([-100,100]),C)[2];np.testing.assert_array_equal(a[:,1],[0,1])
    with self.assertRaises(AssertionError):mo.train(w+2,m,0,p,'M3',np.zeros(2),C)
 def test_R1_all_reads(self):
    for model,target,endpoint in itertools.product(C['models'],[0,1],['immediate','none','similar','dissimilar','suppressed','naive','relearn','isolated']):
     st=fresh(2,C);st['matches'][:]=.8;before=copy.deepcopy(st);rr=[stream(9,model,target,endpoint,i,'read') for i in range(2)];cr=[stream(9,model,target,endpoint,i,'cat') for i in range(2)]
     state_before=copy.deepcopy(rr[0].bit_generator.state);z=sample_block(st,C,rr,cr,target,endpoint=='suppressed');equal_state(st,before);self.assertFalse(state_before==rr[0].bit_generator.state);self.assertTrue((z.sum(1)==20).all())
 def test_R1_detects_mutation(self):
    for field in ['weights','matches']:
     st=fresh(2,C)
     def bad(s):s[field][0,0]+=.1
     with self.assertRaises(AssertionError):invariant_read(st,bad)
 def test_suppression(self):
    q=mo.probabilities(np.full((2,2),.5),np.ones((2,2)),np.zeros((2,20,2)),C,1)
    np.testing.assert_allclose(q[:,:,1],.02/3);np.testing.assert_allclose(q.sum(-1),1)
 def test_crossings_and_censor(self):
    a=np.full((4,10),16);a[0,:2]=17;a[1,-2:]=17;a[3,::2]=20
    y,d=first_crossing(a);np.testing.assert_array_equal(y,[20,100,100,100]);np.testing.assert_array_equal(d,[1,1,0,0])
    for bad in [a[:,:9],a.astype(float),a-30]:
     with self.assertRaises(ValueError):first_crossing(bad)
 def test_censor_combinations(self):
    for naive,relearn in itertools.product([False,True],repeat=2):
     f=fixture()
     for d in f:
      for key,cross in [('naive',naive),('relearn',relearn)]:
       if cross:f[d][key][:,:2,:]=[17,3,0]
     z=build_sets(f,2)['C10'];self.assertTrue(np.isfinite(z).all());self.assertAlmostEqual(z[7],int(relearn)-int(naive))
 def test_features_dimensions_signs_whitelist(self):
    f=fixture();f['B']['endpoints'][:,4]=[16,4,0];f['B']['endpoints'][:,2]=[8,12,0]
    z=build_sets(f,2)
    for k,v in DIMS.items():self.assertEqual(len(z[k]),v)
    self.assertAlmostEqual(z['joint'][4],.2);self.assertAlmostEqual(z['joint'][5],.2)
    f['B']['weights']=np.zeros(2)
    with self.assertRaises(ValueError):build_sets(f,2)
 def test_corrupt_count_rejected(self):
    f=fixture();f['B']['endpoints'][0,0,0]=11
    with self.assertRaises(ValueError):build_sets(f,2)
 def test_R2_availability_serialization(self):
    r=ratio(0,0);self.assertIsNone(json.loads(json.dumps(r,allow_nan=False))['value']);self.assertEqual(format_ratio(r),'unavailable (denominator=0)');self.assertEqual(ratio(0,20)['value'],0)
    with self.assertRaises(ValueError):ratio(1,0)
    with self.assertRaises(ValueError):window([],params(),0)
 def test_R2_M1_fixed_window(self):
    p=params();st=fresh(2,C);a=np.full((2,2),.3);trace=[dict(before=copy.deepcopy(st),after=copy.deepcopy(st),activity=a,potentiation=np.zeros_like(a),depression=np.zeros_like(a)) for _ in range(20)]
    rows=window(trace,p,0)
    for row in rows:self.assertIsNone(row['conditional_ltd_decrement']['value']);self.assertEqual(row['actual_ltd_frequency']['value'],0);self.assertEqual(row['ltd_interval_occupancy'],0 if .3<BASE['theta_d'] else 1)
 def test_reference_recursion_exhaustive(self):
    path=[.6,.95]*5;q=[binomial_tail(p) for p in path];ref=0
    for bits in itertools.product([0,1],repeat=10):
     if any(bits[k] and bits[k+1] for k in range(9)):ref+=np.prod([q[k] if b else 1-q[k] for k,b in enumerate(bits)])
    self.assertAlmostEqual(crossing_probability(path),ref,places=12)
 def test_poisson_reference(self):
    p=.5+.02*np.arange(20);dist=np.zeros(21);dist[0]=1
    for i,v in enumerate(p):
     old=dist.copy();dist[0]=old[0]*(1-v)
     for j in range(1,i+2):dist[j]=old[j]*(1-v)+old[j-1]*v
    self.assertAlmostEqual(poisson_tail(p),dist[17:].sum(),places=12)
 def test_sampler_controls(self):self.assertTrue(all(r['passed'] for r in calibration()))
 def test_sampling_streams(self):
    c=dict(C,participants=3,base_draws=2);b=base_draws(c);self.assertEqual(b,base_draws(c));p,h=participants(b[0],c,'M3',0,0,'heterogeneous');q,_=participants(b[0],c,'M3',0,0,'heterogeneous')
    for k in p:np.testing.assert_array_equal(p[k],q[k])
    self.assertNotEqual(stream(1,'a').random(),stream(1,'b').random())
 def test_folds(self):
    groups=np.repeat(np.arange(256),70);f=fold_map(groups,505002,5);self.assertEqual(sorted(list(f.values()).count(i) for i in range(5)),[51,51,51,51,52])
    for fold in range(5):
     train=[g for g in f if f[g]!=fold];inner=fold_map(train,505100+fold,4);self.assertTrue(set(inner).isdisjoint({g for g in f if f[g]==fold}))
 def test_scores_and_gate(self):
    p=np.eye(7);self.assertTrue(np.isfinite(row_loss(np.arange(7),p)).all())
    loss=dict(standard=1.,joint=.5,best_single=.7,repeated=.8,benchmark=.4);ci={k:[.01,.4] for k in ['standard_joint','single_joint','repeated_joint','standard_benchmark']}
    self.assertTrue(gate(loss,ci)['computational_pass']);self.assertFalse(gate(loss,ci)['G2_pass'])
    for key in ci:
     bad=copy.deepcopy(ci);bad[key][0]=0;self.assertFalse(gate(loss,bad)['computational_pass'])
    loss['benchmark']=1.1;self.assertIsNone(gate(loss,ci)['K'])
    loss['benchmark']=.6;self.assertGreater(gate(loss,ci)['K'],1)
 def test_cluster_bootstrap(self):
    groups=np.repeat(np.arange(4),14);y=np.tile(np.repeat(np.arange(7),2),4);pred={}
    for name,p in [('standard',.3),('joint',.6),('best_single',.5),('repeated',.4),('benchmark',.7)]:
     a=np.full((len(y),7),(1-p)/6);a[np.arange(len(y)),y]=p;pred[name]=a
    r=bootstrap(y,pred,groups,dict(C,bootstrap_resamples=50));self.assertAlmostEqual(r['losses']['joint'],-np.log(.6));self.assertAlmostEqual(r['intervals']['single_joint'][0],np.log(.6/.5))
 def test_integrity_detection(self):
    with tempfile.TemporaryDirectory(prefix='path with spaces ') as tmp:
     p=Path(tmp);(p/'x').write_text('a');(p/'PACKAGE_MANIFEST.json').write_text(json.dumps({'sha256':{'x':sha(p/'x')}}));verify(p);(p/'x').write_text('b')
     with self.assertRaises(RuntimeError):verify(p)
 def test_degeneracy_reference(self):
    p=dict(BASE);p['decay']=.004;self.assertTrue(legacy_degenerate('M2',p,.5,-.1));self.assertTrue(legacy_degenerate('M3',p,.01,-.1));self.assertFalse(legacy_degenerate('M1',p,0,0))
 def test_protocol_wiring_with_test_doubles(self):
    c=dict(C,participants=2)
    def fake_train(w,m,target,p,model,eps,c):return w.copy(),m.copy(),np.ones_like(w),np.zeros_like(w),np.zeros_like(w),np.zeros_like(w)
    def fake_tick(w,m,*args,**kw):return w.copy(),m.copy()
    def fake_read(st,c,*args,**kw):return np.tile([10,8,2],(2,1))
    with patch('bispm.protocol.mo.train',side_effect=fake_train) as tr,patch('bispm.protocol.mo.retention_tick',side_effect=fake_tick) as rt,patch('bispm.protocol.sample_block',side_effect=fake_read):
     b,d,h=generate_dataset(BASE,c,'M3',0,0,'heterogeneous')
    self.assertEqual(tr.call_count,520);self.assertEqual(rt.call_count,72);self.assertEqual(sum(v['endpoints'].sum()+v['naive'].sum()+v['relearn'].sum() for v in b.values()),2000)
    build_sets(b,2);self.assertEqual(len(d['B']['relearn']),100)
 def test_fitting_routing_with_fake_estimator(self):
    groups=np.repeat(np.arange(10),7);y=np.tile(np.arange(7),10);X={k:np.zeros((70,v)) for k,v in DIMS.items()}
    class Fake:
     def fit(self,x,y):return self
     def predict_proba(self,x):return np.full((len(x),7),1/7)
    with patch('bispm.evaluation.estimator',return_value=Fake()):pred,audit,folds=evaluate(X,y,groups,dict(C,C_grid=[.01,.1],leaf_grid=[1,5]))
    self.assertTrue(all(a['chosen'][0]=='S' for a in audit if a['name']=='best_single'));self.assertTrue(all(a['chosen'][1]=='logistic' for a in audit if a['name']=='benchmark'))
    self.assertTrue(all(a['chosen'][2]==5 for a in audit if a['name']=='nonlinear_joint'))
if __name__=='__main__':unittest.main()

class AdditionalChecks(unittest.TestCase):
 def test_retention_order_fixture(self):
    p=params();w=np.full((2,2),.5);m=np.ones_like(w);eps=np.zeros(2);bg=np.zeros((2,2));u=np.ones(2)
    a,b=mo.retention_tick(w,m,p,'M2',0,eps,u,bg,C);np.testing.assert_allclose(a,w*(1-.016))
    a,b=mo.retention_tick(w,m,p,'M6',.75,eps,u,bg,C,original=1);np.testing.assert_allclose(b[:,0],1);np.testing.assert_allclose(b[:,1],.84)
    a,b=mo.retention_tick(w,m,p,'M3b',0,eps,u,bg,C);np.testing.assert_array_equal(a,w)
 def test_inactive_parameters_no_weight_effect(self):
    p=params();q=copy.deepcopy(p);q['eta_d'][:]=.9;q['decay'][:]=.9;q['capacity'][:]=.1
    w=np.full((2,2),.5);m=np.ones_like(w)
    for a,b in zip(mo.train(w,m,0,p,'M1',np.zeros(2),C),mo.train(w,m,0,q,'M1',np.zeros(2),C)):np.testing.assert_array_equal(a,b)
 def test_no_overwrite(self):
    from bispm.reporting import write_json_new
    with tempfile.TemporaryDirectory() as tmp:
     p=Path(tmp)/'x.json';write_json_new(p,{'a':1})
     with self.assertRaises(FileExistsError):write_json_new(p,{'a':2})
 def test_regions_missing_class(self):
    from bispm.reporting import descriptive
    y=np.arange(7);p=np.full((7,7),1/7);r=descriptive(y,{'x':p},np.arange(7),{'only_M1':y==0})['x']['regions']['only_M1'];self.assertFalse(r['seven_class_balanced_claim']);self.assertIsNone(r['within_class_loss']['1'])
 def test_validity_reference_port(self):
    import importlib.util,sys
    from bispm.validity import legacy_bootstrap
    spec=importlib.util.spec_from_file_location('old_study',ROOT/'archive/study.py');old=importlib.util.module_from_spec(spec)
    with patch.dict(sys.modules,{'model':mo}):spec.loader.exec_module(old)
    rows=[]
    for mode,model,arm,g in itertools.product([0,1],C['models'],['isolated_B','isolated_C'],range(3)):
     rows.append(dict(mode=mode,model=model,arm=arm,phase='all',metric='accuracy',mean=.9+.01*g,vector=g,category='uniform'))
    c=dict(C,bootstrap_resamples=20);new=legacy_bootstrap(c,rows)
    with tempfile.TemporaryDirectory() as tmp:ref,spread=old.bootstrap_report(c,rows,Path(tmp))
    self.assertEqual([r['lower_one_sided_95'] for r in ref],[r['lower_one_sided_95'] for r in new['reference_results']]);self.assertEqual([r['upper_95_spread'] for r in spread],[r['upper_95_spread'] for r in new['reference_spread']])

class DependencyChecks(unittest.TestCase):
 def test_estimators_on_fabricated_features(self):
    # Deliberately unrelated to memory-model output; only library API/probability checks.
    from bispm.evaluation import estimator
    x=np.random.default_rng(9).normal(size=(70,3));y=np.tile(np.arange(7),10)
    for kind,value in [('logistic',.01),('forest',20)]:
     fit=estimator(kind,value,9).fit(x,y);q=fit.predict_proba(x[:4]);self.assertEqual(q.shape,(4,7));np.testing.assert_allclose(q.sum(1),1)
