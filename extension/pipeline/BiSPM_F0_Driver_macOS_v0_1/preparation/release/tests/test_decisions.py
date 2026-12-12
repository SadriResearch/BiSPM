"""Fabricated-input tests for the accepted 0.5.4 contract."""
import copy,json,unittest,os
from pathlib import Path
from unittest.mock import patch
import numpy as np
from bispm.acquisition import expected_cells,adjudicate_a1_i,select_a1_i,validate_reference_rows,reference_rows
from bispm.validity import legacy_bootstrap
from bispm.regions import parameter_flag,predicates,indexed_dataset,vector_fractions,fractional_report,MODELS
from bispm.features import build_sets
from bispm.evaluation import evaluate,bootstrap
from test_implementation import C,BASE,fixture,params

def save(name,obj):
 if os.environ.get('BISPM_SOFTWARE_EVIDENCE'):(Path(os.environ['BISPM_SOFTWARE_EVIDENCE'])/name).write_text(json.dumps(obj,indent=2,allow_nan=False))
def config(**kw):return dict(C,**{'base_draws':4,'repeats':2,'participants':4,'bootstrap_resamples':80,**kw})
def refs(c):
 rows=[]
 for mode in (0,1):
  for model in MODELS:
   for d in 'BC':
    cells=[('isolated_'+d,'all','accuracy'),('naive_'+d,'all','crossing'),('relearn_'+d,'all','crossing')]
    if model in ('M3','M3b','M4'):cells += [('relearn_'+d,p,'selective_episode') for p in ('interference','relearning')]
    for arm,phase,metric in cells:
     for g in range(c['base_draws']):rows.append(dict(category='uniform',mode=mode,model=model,arm=arm,phase=phase,metric=metric,vector=g,repeat=0,participants=c['participants'],mean=.91+.001*g if metric=='accuracy' else .3+.01*g))
 return rows

def archive(c):
 n=c['participants'];latent={};behavior=fixture(n)
 for target,d in enumerate('BC'):
  p=params(n);w=np.full((n,2),.6);matches=np.ones_like(w)
  def trace(events,comp):
   nonlocal w
   out=[]
   for j in range(events):
    before=dict(weights=w.copy(),matches=matches.copy());v=w.copy();v[:,comp]-=.001
    de=np.zeros((n,2));de[:,comp]=.001;a=np.ones((n,2));a[:,comp]=.5
    out.append(dict(before=before,after=dict(weights=v.copy(),matches=matches.copy()),activity=a,potentiation=np.zeros((n,2)),depression=de));w=v
   return out
  inter=trace(20,target);relearn=trace(100,1-target)
  latent[d]=dict(parameters=p,interference=inter,relearn=relearn,isolated_counts=np.tile([18,1,1],(n,1)))
 return behavior,latent

def meta(model='M3',repeat=0):return dict(model=model,mode='heterogeneous',base_draw=0,repeat=repeat)
def region_fixture(c):
 rows=[];pred={'standard':{},'joint':{}}
 for model in MODELS:
  for g in range(c['base_draws']):
   for rep in range(c['repeats']):
    num=(g+rep+MODELS.index(model))%(c['participants']+1);app=model in ('M3','M3b','M4')
    rows.append(dict(model=model,base_draw=g,repeat=rep,mode='heterogeneous',direction='B',window='relearn_1_20',denominator=c['participants'],numerators={'P':num,'B':num if app else None,'U':num},qP=num/c['participants'],qB=num/c['participants'] if app else None,qU=num/c['participants']))
    for name,inc in [('standard',0),('joint',.1)]:
     prob=.3+.03*g+.01*rep+.01*MODELS.index(model)+inc;q=np.full(7,(1-prob)/6);q[MODELS.index(model)]=prob;pred[name][(model,g,rep)]=q
 return rows,pred

class DecisionChecks(unittest.TestCase):
 def test_a1_repeat_zero_and_full_reference_rng(self):
  c=config();rows=refs(c);self.assertEqual(len(expected_cells(c)),108)
  expected=legacy_bootstrap(c,validate_reference_rows(c,rows));out=adjudicate_a1_i(c,rows)
  self.assertEqual(out['legacy_reference'],expected);self.assertEqual(len(out['A1_I']['accuracy']),28);self.assertEqual(len(out['A1_I']['spread']),4);self.assertTrue(out['A1_I']['passed'])
  changed=copy.deepcopy(rows)
  for r in changed:
   if r['arm'].startswith('naive'):r['mean']=0
  self.assertEqual(adjudicate_a1_i(c,changed)['A1_I'],out['A1_I'])
  self.assertEqual(adjudicate_a1_i(c,rows+[dict(r,repeat=1,mean=0) for r in rows]),out)
  self.assertEqual(adjudicate_a1_i(c,list(reversed(rows))),out);save('A1_I_fabricated_reference.json',out)
 def test_a1_boundaries_and_missing_malformed_cells(self):
  c=config();rows=refs(c);r=adjudicate_a1_i(c,rows)['legacy_reference']
  for v in r['reference_results']:
   if v['metric']=='accuracy':v['lower_one_sided_95']=.85
  for v in r['reference_spread']:v['upper_95_spread']=.02
  self.assertTrue(select_a1_i(c,r)['passed'])
  bad=copy.deepcopy(r);next(v for v in bad['reference_results'] if v['metric']=='accuracy')['lower_one_sided_95']=np.nextafter(.85,0);self.assertFalse(select_a1_i(c,bad)['passed'])
  bad=copy.deepcopy(r);bad['reference_spread'][0]['upper_95_spread']=np.nextafter(.02,1);self.assertFalse(select_a1_i(c,bad)['passed'])
  for bad in [rows[:-1],rows+[rows[0]],[dict(rows[0],mean=float('nan'))]+rows[1:],[dict(rows[0],phase='second_association')]+rows[1:],[dict(rows[0],category='corner')]+rows[1:]]:
   with self.assertRaises(ValueError):adjudicate_a1_i(c,bad)
 def test_parameter_cutoff_equalities_and_logical_distinctions(self):
  for m,key,cut,sign in [('M2','decay',.005,-1),('M4','decay',.005,-1),('M3b','pbg',.05,-1),('M5','capacity',1.55,1),('M6','phi',.05,-1)]:
   self.assertFalse(parameter_flag(m,dict(BASE,**{key:cut})));self.assertTrue(parameter_flag(m,dict(BASE,**{key:cut+sign*1e-6})))
  self.assertFalse(parameter_flag('M1',BASE));self.assertFalse(parameter_flag('M3',BASE))
  r=dict(events=20,ltd_interval_occupancy=.05,potentiation_occupancy=.5,net_competitor_change=-.01,actual_ltd_updates=1)
  self.assertTrue(predicates('M3',BASE,r)['S']);self.assertFalse(predicates('M3',BASE,r)['B'])
  for changes in [dict(potentiation_occupancy=.6),dict(actual_ltd_updates=0)]:
   q=predicates('M3',BASE,dict(r,**changes));self.assertFalse(q['B']);self.assertFalse(q['S'])
  self.assertTrue(predicates('M3',BASE,dict(r,net_competitor_change=0))['B']);self.assertIsNone(predicates('M1',BASE,r)['B'])
 def test_union_before_averaging_and_mixed_participants(self):
  flags=[]
  for P,B in [(1,1),(1,0),(0,1),(0,0)]:
   r=dict(events=20,ltd_interval_occupancy=0 if B else .5,potentiation_occupancy=0,net_competitor_change=-.01,actual_ltd_updates=1)
   flags.append(predicates('M4',dict(BASE,decay=.004 if P else .01),r))
  self.assertEqual(sum(r['U'] for r in flags)/4,.75);self.assertEqual(sum(r['P'] for r in flags)/4,.5);self.assertEqual(sum(r['B'] for r in flags)/4,.5);save('participant_predicate_fixture.json',flags)
 def test_indexed_phase_identity_and_future_window_invariance(self):
  c=config();b,l=archive(c);out=indexed_dataset(l,BASE,c,meta());self.assertEqual(len(out),14)
  for r in out:
   self.assertEqual(r['competitor'],r['direction'] if r['phase']=='interference' else ('C' if r['direction']=='B' else 'B'));self.assertEqual(r['qS'],1);self.assertEqual(r['qU'],0)
  altered=copy.deepcopy(l)
  for t in altered['B']['relearn'][80:]:t['activity'][:,1]=.9
  updated=indexed_dataset(altered,BASE,c,meta());earlier=lambda x:[r for r in x if r['direction']=='B' and r['window']=='relearn_1_20']
  self.assertEqual(earlier(updated),earlier(out));self.assertNotEqual(updated,out)
  all_repeats=out+indexed_dataset(l,BASE,c,meta(repeat=1));self.assertEqual(len(vector_fractions(all_repeats,c)),14)
  with self.assertRaises(ValueError):vector_fractions(out,c)
  with self.assertRaises(ValueError):vector_fractions([r for r in all_repeats if r['window']!='relearn_full'],c)
  save('indexed_window_fixture.json',out)
 def test_invalid_windows_and_zero_event_conditionals(self):
  c=config();b,l=archive(c)
  for mutation in ('short','negative','nonfinite','discontinuous','unshared'):
   z=copy.deepcopy(l)
   if mutation=='short':z['B']['relearn'].pop()
   elif mutation=='negative':z['B']['relearn'][0]['depression'][0,1]=-.01
   elif mutation=='nonfinite':z['B']['relearn'][0]['activity'][0,1]=np.nan
   elif mutation=='discontinuous':z['B']['relearn'][1]['before']['weights'][0,1]+=.01
   else:z['C']['parameters']['eta_d'][0]+=.01
   with self.assertRaises(ValueError):indexed_dataset(z,BASE,c,meta())
  for d in 'BC':
   for phase in ('interference','relearn'):
    for t in l[d][phase]:t['depression'][:]=0
  out=indexed_dataset(l,BASE,c,meta(model='M1'))
  for r in out:
   self.assertIsNone(r['qB']);self.assertEqual(r['qU'],0)
   for p in r['participants']:
    self.assertEqual(p['actual_ltd_frequency']['value'],0);self.assertEqual(p['conditional_ltd_decrement']['status'],'unavailable');self.assertEqual(p['conditional_ltd_decrement']['denominator'],0)
 def test_adapter_target_count_order_and_reference_schema(self):
  c=config();b,l=archive(c);r=reference_rows(b,l,BASE,c,meta());self.assertEqual(len(r),10)
  for row in r:self.assertEqual(row['mean'],.9 if row['metric']=='accuracy' else 0 if row['metric']=='crossing' else 1)
  for model in MODELS:self.assertEqual(len(reference_rows(b,l,BASE,c,meta(model=model))),10 if model in ('M3','M3b','M4') else 6)
 def test_fractional_losses_decomposition_and_key_alignment(self):
  c=config();rows,pred=region_fixture(c);out=fractional_report(rows,pred,c,contrasts=[('standard','joint')])
  for model in MODELS:
   rr=[r for r in rows if r['model']==model];q=np.array([r['qU'] for r in rr]);loss=np.array([-np.log(pred['standard'][(r['model'],r['base_draw'],r['repeat'])][MODELS.index(model)]) for r in rr])
   lf=out['parts']['flag'][model]['losses']['standard'];lc=out['parts']['complement'][model]['losses']['standard']
   self.assertAlmostEqual(lf,float(sum(q*loss)/sum(q)));self.assertAlmostEqual(float(q.mean()*lf+(1-q.mean())*lc),float(loss.mean()))
   self.assertEqual(out['parts']['flag'][model]['positive_weight_datasets'],sum(q>0));self.assertEqual(out['parts']['flag'][model]['participant_count'],float(sum(q)*c['participants']))
  self.assertEqual(fractional_report(list(reversed(rows)),pred,c,contrasts=[('standard','joint')]),out)
  bad=copy.deepcopy(pred);bad['joint'].pop(next(iter(bad['joint'])))
  with self.assertRaises(ValueError):fractional_report(rows,bad,c)
  save('fractional_region_fixture.json',out)
 def test_paired_bootstrap_independent_reference_and_partial_undefined(self):
  c=config(base_draws=3,bootstrap_resamples=5000);rows,pred=region_fixture(c)
  for r in rows:r['qU']=1. if r['base_draw']==0 else 0.;r['numerators']['U']=c['participants'] if r['base_draw']==0 else 0
  out=fractional_report(rows,pred,c,contrasts=[('standard','joint')]);vals=[];missing=0
  draws=np.random.default_rng(c['bootstrap_seed']).integers(0,3,(5000,3))
  for draw in draws:
   a=[];b=[]
   for g in draw:
    for r in rows:
     if r['base_draw']==g and r['qU']:
      key=(r['model'],r['base_draw'],r['repeat']);k=MODELS.index(r['model']);a.append(-np.log(pred['standard'][key][k]));b.append(-np.log(pred['joint'][key][k]))
   if a:vals.append(np.mean(a)-np.mean(b))
   else:missing+=1
  got=out['parts']['flag']['all_available']['contrasts']['standard minus joint']
  self.assertGreater(missing,0);self.assertLess(missing,5000);self.assertEqual(got['defined_draws'],len(vals));self.assertEqual(got['undefined_fraction'],missing/5000);np.testing.assert_allclose(got['interval'],np.quantile(vals,[.025,.975]),atol=1e-14)
  save('partial_undefined_region_fixture.json',got)
 def test_region_zero_one_missing_class_and_applicability(self):
  c=config();rows,pred=region_fixture(c)
  for q in (0,1):
   rr=copy.deepcopy(rows)
   for r in rr:r['qU']=q;r['numerators']['U']=q*c['participants']
   out=fractional_report(rr,pred,c);empty=out['parts']['flag' if q==0 else 'complement']['all_available']
   self.assertIsNone(empty['losses']['joint']);self.assertEqual(empty['sum_weights'],0);self.assertEqual(empty['intervals']['joint']['undefined_fraction'],1)
  rr=[r for r in rows if r['model']!='M1'];pp={n:{k:v for k,v in p.items() if k[0]!='M1'} for n,p in pred.items()};out=fractional_report(rr,pp,c);self.assertIsNone(out['parts']['flag']['equal_class_loss']['joint'])
  out=fractional_report(rows,pred,c,flag='B');self.assertEqual(out['parts']['complement']['M1']['sum_weights'],0)
  with self.assertRaises(ValueError):fractional_report(rows+rows[:1],pred,c)
  bad=copy.deepcopy(rows);bad[0]['qU']=.123
  with self.assertRaises(ValueError):fractional_report(bad,pred,c)
 def test_region_exports_leave_features_and_fitting_untouched(self):
  c=config(base_draws=10,repeats=1);b,l=archive(c);X0=build_sets(b,4)
  groups=np.repeat(np.arange(10),7);y=np.tile(np.arange(7),10);X={k:np.tile(v,(70,1)) for k,v in X0.items()};before={k:v.copy() for k,v in X.items()};fitted=[]
  class Spy:
   def fit(self,x,y):self.mean=x.mean(0);fitted.append(self.mean.copy());return self
   def predict_proba(self,x):return np.full((len(x),7),1/7)
  with patch('bispm.evaluation.estimator',side_effect=lambda *a:Spy()):out,audit,fold=evaluate(X,y,groups,dict(c,C_grid=[1],leaf_grid=[1]))
  state=copy.deepcopy((out,audit,fold,fitted));gate_before=bootstrap(y,out,groups,c)['gate'];indexed_dataset(l,BASE,c,meta());rows,_=region_fixture(c)
  pred={name:{(MODELS[int(k)],int(g),0):p[i] for i,(k,g) in enumerate(zip(y,groups))} for name,p in out.items()}
  with patch('bispm.evaluation.estimator',side_effect=AssertionError('report attempted fit')):fractional_report(rows,pred,c)
  for k in X:np.testing.assert_array_equal(X[k],before[k]);np.testing.assert_array_equal(build_sets(b,4)[k],X0[k])
  for k in out:np.testing.assert_array_equal(out[k],state[0][k])
  self.assertEqual(audit,state[1]);self.assertEqual(fold,state[2]);self.assertEqual(len(fitted),len(state[3]))
  for a,b0 in zip(fitted,state[3]):np.testing.assert_array_equal(a,b0)
  self.assertEqual(bootstrap(y,out,groups,c)['gate'],gate_before)

 def test_a1_declared_dimensions_reference(self):
  rows=refs(C)
  for r in rows:r['mean']=.9 if r['metric']=='accuracy' else .3
  out=adjudicate_a1_i(C,rows)
  self.assertEqual(len(rows),108*256);self.assertTrue(out['A1_I']['passed'])
  self.assertEqual(len(out['A1_I']['accuracy']),28);self.assertEqual(len(out['A1_I']['spread']),4)
  save('A1_I_declared_dimensions_fixture.json',out)
