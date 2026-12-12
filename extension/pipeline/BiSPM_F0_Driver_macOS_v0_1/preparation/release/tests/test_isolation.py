"""State-marker and row-access oracles; no scientific trajectories or fits."""
import unittest,copy,json,os
from pathlib import Path

def save_fixture(name,data):
 path=os.environ.get("BISPM_SOFTWARE_EVIDENCE")
 if path:
  with (Path(path)/name).open("x") as f:json.dump(data,f,indent=2)

from unittest.mock import patch
import numpy as np
from bispm import protocol as pr,evaluation as ev
from bispm.features import DIMS
from test_implementation import C,BASE

class IsolationChecks(unittest.TestCase):
 def test_branch_state_markers_and_budget(self):
  for model in C['models']:
   with self.subTest(model=model):
    reads=[];initial=C['initial_weight'];match=C['initial_match']
    def train(w,m,target,*args):
     v=w.copy();v[:,target]+=1;u=m.copy();u[:,target]+=2
     return v,u,np.ones_like(w),np.zeros_like(w),np.zeros_like(w),np.zeros_like(w)
    def tick(w,m,p,model,x,*args,**kw):return w.copy()+10+x,m.copy()+20+x
    def read(st,c,rr,cr,target,suppress=False):
     reads.append((target,suppress,copy.deepcopy(st)));return np.tile([10,8,2],(2,1))
    with patch('bispm.protocol.mo.train',side_effect=train),patch('bispm.protocol.mo.retention_tick',side_effect=tick),patch('bispm.protocol.sample_block',side_effect=read):
     behavior,latent,_=pr.generate_dataset(BASE,dict(C,participants=2),model,0,0,'heterogeneous')
    checkpoint=np.full((2,2),initial+20)
    for target,d in enumerate(['B','C']):
     rows=[r for r in reads if r[0]==target];self.assertEqual(len(rows),26)
     np.testing.assert_allclose(rows[0][2]['weights'],checkpoint)
     self.assertEqual((rows[0][2]['events'],rows[0][2]['ticks']),(40,0))
     for j,(condition,x) in enumerate([('none',0),('similar',.75),('dissimilar',.05)],1):
      np.testing.assert_allclose(rows[j][2]['weights'],checkpoint+12*(10+x))
      np.testing.assert_allclose(rows[j][2]['matches'],match+40+12*(20+x))
      self.assertEqual((rows[j][2]['events'],rows[j][2]['ticks']),(40,12))
      np.testing.assert_allclose(latent[d]['retention'][condition][0]['weights_before'],checkpoint)
     self.assertTrue(rows[4][1]);np.testing.assert_array_equal(rows[4][2]['weights'],rows[1][2]['weights'])
     first=latent[d]['relearn'][0]['before'];np.testing.assert_allclose(first['weights'],checkpoint);self.assertEqual((first['events'],first['ticks']),(40,0))
     np.testing.assert_allclose(latent[d]['naive'][0]['before']['weights'],initial)
     for j in range(10):
      expected=checkpoint.copy();expected[:,target]+=10*(j+1)
      np.testing.assert_allclose(rows[5+j][2]['weights'],expected);self.assertEqual(rows[5+j][2]['ticks'],0)
      expected=np.full((2,2),initial);expected[:,target]+=10*(j+1)
      np.testing.assert_allclose(rows[15+j][2]['weights'],expected)
     expected=np.full((2,2),initial);expected[:,target]+=20
     np.testing.assert_allclose(rows[25][2]['weights'],expected);self.assertEqual(rows[25][2]['events'],20)
    total=sum(v['endpoints'].sum()+v['naive'].sum()+v['relearn'].sum() for v in behavior.values())+sum(v['isolated_counts'].sum() for v in latent.values())
    self.assertEqual(total,2080) # two fabricated participants, 1040 each
    save_fixture("branch_"+model+".json",[{"target":t,"suppressed":su,"events":st["events"],"ticks":st["ticks"],"weights":st["weights"].tolist(),"matches":st["matches"].tolist()} for t,su,st in reads])

 def test_branch_oracle_rejects_checkpoint_alias(self):
  # Demonstrate that a mutation through an alias is detected by the production invariant.
  original=pr.fresh(2,C);saved=copy.deepcopy(original);alias=original;alias['weights'][0,0]+=1
  with self.assertRaises(AssertionError):pr.equal_state(original,saved)

 def test_nested_selection_and_scaler_row_access(self):
  from sklearn.preprocessing import StandardScaler
  groups=np.repeat(np.arange(10),14);y=np.tile(np.repeat(np.arange(7),2),10);ids=np.arange(len(y))
  X={name:np.tile(ids[:,None],(1,dim)).astype(float) for name,dim in DIMS.items()}
  outer=ev.fold_map(groups,C['split_seed'],5);records=[];select_calls=[];real_choose=ev.choose
  def rowids(x):return tuple(int(v) for v in x[:,0])
  class Spy:
   def __init__(self,kind,seed):self.kind=kind;self.seed=seed;self.scaler=StandardScaler();self.record={};records.append(self.record)
   def fit(self,x,labels):
    self.record.update(kind=self.kind,fold=self.seed-C['forest_seed'],fit=rowids(x))
    np.testing.assert_array_equal(labels,y[list(self.record['fit'])])
    if self.kind=='logistic':
     # Actual scaler runs only on supplied fitting rows; capture input before transform.
     self.record['scaler_fit']=rowids(x);self.scaler.fit(x)
     np.testing.assert_allclose(self.scaler.mean_,x.mean(0))
    return self
   def predict_proba(self,x):
    self.record['predict']=rowids(x)
    if self.kind=='logistic':self.scaler.transform(x)
    return np.full((len(x),7),1/7)
  def choose(opts,xt,labels,g,inner,seed):
   fold=seed-C['forest_seed'];allowed=np.flatnonzero([outer[int(a)]!=fold for a in groups])
   for matrix in xt.values():np.testing.assert_array_equal(matrix[:,0],allowed)
   np.testing.assert_array_equal(labels,y[allowed]);np.testing.assert_array_equal(g,groups[allowed]);select_calls.append((fold,len(opts)))
   return real_choose(opts,xt,labels,g,inner,seed)
  with patch('bispm.evaluation.estimator',side_effect=lambda kind,value,seed:Spy(kind,seed)),patch('bispm.evaluation.choose',side_effect=choose):
   out,audit,_=ev.evaluate(X,y,groups,dict(C,C_grid=[.01,.1],leaf_grid=[1,5]))
  self.assertEqual(len(select_calls),5*(len(DIMS)+3))
  self.assertEqual(len(records),sum(4*n+1 for _,n in select_calls))
  for r in records:
   fold=r['fold'];train=set(np.flatnonzero([outer[int(a)]!=fold for a in groups]));test=set(ids)-train
   fit=set(r['fit']);predict=set(r['predict']);self.assertTrue(fit<=train);self.assertTrue(fit.isdisjoint(predict))
   if fit==train:self.assertEqual(predict,test)
   else:
    inner=ev.fold_map(groups[sorted(train)],C['inner_seed']+fold,4)
    pairs=[(train-{i for i in train if inner[int(groups[i])]==k},{i for i in train if inner[int(groups[i])]==k}) for k in range(4)]
    self.assertIn((fit,predict),pairs)
   if r['kind']=='logistic':self.assertEqual(r['scaler_fit'],r['fit'])
  self.assertEqual({r['kind'] for r in records},{'logistic','forest'})
  save_fixture('row_access.json',{'fixture_only':True,'records':records,'selection_calls':select_calls})

 def test_row_access_guard_rejects_held_out_fit(self):
  def guard(fit,allowed):
   if not set(fit)<=set(allowed):raise AssertionError('held-out fitting row')
  guard([0,1],[0,1,2])
  with self.assertRaises(AssertionError):guard([0,3],[0,1,2])

 def test_production_pipeline_scaler_training_rows(self):
  from sklearn.base import BaseEstimator
  from sklearn.preprocessing import StandardScaler
  logged=[];original=StandardScaler.fit
  train=np.array([[0.,10.],[2.,20.],[4.,30.],[6.,40.]])
  held=np.array([[100.,200.],[300.,400.]])
  class FabricatedClassifier(BaseEstimator):
   def fit(self,x,y):self.seen=x.copy();self.classes_=np.arange(7);self.fitted_=True;return self
   def predict_proba(self,x):self.predicted=x.copy();return np.full((len(x),7),1/7)
  def fit_scaler(s,x,*args,**kw):logged.append(x.copy());return original(s,x,*args,**kw)
  pipeline=ev.estimator('logistic',.01,9)
  self.assertIsInstance(pipeline.steps[0][1],StandardScaler)
  classifier=FabricatedClassifier();pipeline.steps[-1]=(pipeline.steps[-1][0],classifier)
  with patch.object(StandardScaler,'fit',new=fit_scaler):pipeline.fit(train,np.array([0,1,2,3]));pipeline.predict_proba(held)
  self.assertEqual(len(logged),1);np.testing.assert_array_equal(logged[0],train)
  mean=train.mean(0);scale=train.std(0)
  np.testing.assert_allclose(classifier.seen,(train-mean)/scale)
  np.testing.assert_allclose(classifier.predicted,(held-mean)/scale)
