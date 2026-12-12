"""Independent fabricated feature/window/uncertainty/decision oracles."""
import unittest,copy,itertools,json,os
from pathlib import Path
import numpy as np
from bispm.features import build_sets,SETS
from bispm.diagnostics import fixed_windows
from bispm.evaluation import bootstrap,gate,balanced_loss,probabilities
from test_implementation import C,params

def save(name,data):
 if os.environ.get('BISPM_SOFTWARE_EVIDENCE'):
  with (Path(os.environ['BISPM_SOFTWARE_EVIDENCE'])/name).open('x') as f:json.dump(data,f,indent=2,allow_nan=False)
def crossing(blocks):
 times=[];events=[]
 for participant in blocks:
  hit=False;previous=False;t=100
  for j,row in enumerate(participant):
   passed=int(row[0])>=17
   if previous and passed:t=(j+1)*10;hit=True;break
   previous=passed
  times.append(t);events.append(int(hit))
 return np.array(times),np.array(events)
def feature_fixture():
 b={}
 for d in range(2):
  e=np.array([[[6+d+j+i,3+(j%2),20-(6+d+j+i)-(3+j%2)] for j in range(5)] for i in range(4)])
  arms=[]
  for arm in range(2):
   a=np.tile([16,3,1],(4,10,1))
   # early crossing, cap crossing, no crossing, middle crossing; differ by arm/direction
   starts=[0,8,None,3] if arm==0 else [2,None,0,6]
   if d:starts=starts[::-1]
   for i,start in enumerate(starts):
    if start is not None:a[i,start:start+2]=[18,1,1]
   arms.append(a)
  b['BC'[d]]=dict(endpoints=e,naive=arms[0],relearn=arms[1])
 return b
class EdgeChecks(unittest.TestCase):
 def test_all_feature_coordinates_independent_oracle(self):
  b=feature_fixture();expected={k:[] for k in ['standard','S','D','C10','SD','SC10','DC10','joint','repeated','broader']};extra=[]
  families={'standard':[],'S':['S'],'D':['D'],'C10':['C10'],'SD':['S','D'],'SC10':['S','C10'],'DC10':['D','C10'],'joint':['S','D','C10']}
  for direction in ['B','C']:
   v=b[direction];e=v['endpoints'].sum(axis=0)/80;yn,dn=crossing(v['naive']);yr,dr=crossing(v['relearn'])
   std=[float(e[j,k]) for j in [0,1] for k in [0,1]]
   f={'S':[float(e[4,0]-e[1,0])],'D':[float(e[3,0]-e[2,0])],'C10':[float(sum(yn)/400),float(sum(dn)/4),float(sum(yn-yr)/400),float(sum(dr-dn)/4)]}
   for key,fs in families.items():expected[key]+=std+sum([f[a] for a in fs],[])
   expected['repeated']+=std+[float(e[j,k]) for j in [2,3] for k in [0,1]]
   expected['broader'] +=[float(e[j,k]) for j in range(5) for k in [0,1]]
   for arm in ['naive','relearn']:expected['broader'] +=[float(v[arm][:,j,k].sum()/80) for j in range(10) for k in [0,1]]
   extra+=f['S']+f['D']+f['C10']
  expected['broader']+=extra;actual=build_sets(b,4)
  for key in expected:np.testing.assert_allclose(actual[key],expected[key],rtol=0,atol=1e-14)
  save('feature_oracle.json',{'expected':expected,'actual':{k:v.tolist() for k,v in actual.items()}})
 def test_latent_sentinels_and_missing_observations(self):
  for name in ['weights','logits','occupancy','exact_probability','plasticity_increment']:
   b=feature_fixture();b['B'][name]=123
   with self.assertRaises(ValueError):build_sets(b,4)
  b=feature_fixture();b['C']['naive']=b['C']['naive'][:,:9]
  with self.assertRaises(ValueError):build_sets(b,4)
 def test_fixed_windows_boundaries_both_directions(self):
  p=params(1)
  def trace(n,offset=0):
   rows=[]
   for j in range(n):
    # Distinct marker slopes on each coordinate, without a memory update.
    before={'weights':np.array([[j+offset,2*(j+offset)]],float)};after={'weights':np.array([[j+offset+1,2*(j+offset+1)]],float)}
    active=.5 if (j//20)%2==0 else .9
    rows.append(dict(before=before,after=after,activity=np.array([[active,active]]),potentiation=np.array([[.01,.02]]),depression=np.array([[.003,.004]])))
   return rows
  l={'parameters':p,'interference':trace(20,200),'relearn':trace(100)}
  for target in [0,1]:
   result=fixed_windows(l,target);self.assertEqual(len(result),7)
   for start in range(0,100,20):
    row=result[f'relearn_{start+1}_{start+20}'][0];self.assertEqual(row['events'],20);self.assertEqual(row['net_competitor_change'],20*(2-target));self.assertEqual(row['gap_start'],(2*target-1)*start)
    self.assertEqual(row['ltd_interval_occupancy'],1 if (start//20)%2==0 else 0)
    self.assertAlmostEqual(row['cumulative_ltd'],20*(.004 if target==0 else .003))
   full=result['relearn_full'][0];self.assertEqual(full['events'],100);self.assertAlmostEqual(full['ltd_interval_occupancy'],.6)
   self.assertEqual(result['interference'][0]['net_competitor_change'],20*(target+1))
  bad=copy.deepcopy(l);bad['relearn']=bad['relearn'][:-1]
  with self.assertRaises(ValueError):fixed_windows(bad,0)
  bad=copy.deepcopy(l);bad['relearn'][20]['activity'][0,0]=np.nan
  with self.assertRaises(ValueError):fixed_windows(bad,1)
 def test_class_balance_and_clip_arithmetic(self):
  y=np.concatenate([np.full(k+1,k) for k in range(7)]);q=np.full((len(y),7),0.)
  for i,k in enumerate(y):q[i]=np.full(7,(1-(.2+.05*k))/6);q[i,k]=.2+.05*k
  self.assertAlmostEqual(balanced_loss(y,q),sum(-np.log(.2+.05*k) for k in range(7))/7)
  p=np.eye(7);expected=(p+ (p==0)*1e-6)/(1+6e-6);np.testing.assert_allclose(probabilities(p),expected,rtol=0,atol=1e-15)
 def test_nonconstant_paired_group_bootstrap(self):
  groups=np.repeat(np.arange(5),14);y=np.tile(np.repeat(np.arange(7),2),5);names=['standard','joint','best_single','repeated','benchmark'];pred={};raw={}
  for j,name in enumerate(names):
   prob=.25+.045*j+.013*groups+.006*y+.003*(np.arange(len(y))%2);q=np.repeat(((1-prob)/6)[:,None],7,axis=1);q[np.arange(len(y)),y]=prob;pred[name]=q;raw[name]=-np.log(prob)
  got=bootstrap(y,pred,groups,C);draws={name:[] for name in names};rng=np.random.default_rng(C['bootstrap_seed'])
  for _ in range(5000):
   sampled=rng.integers(0,5,5)
   for name in names:draws[name].append(float(np.mean([np.mean([raw[name][(groups==g)&(y==k)].mean() for k in range(7)]) for g in sampled])))
  for name in names:self.assertAlmostEqual(got['losses'][name],raw[name].mean())
  for key,a,b in [('standard_joint','standard','joint'),('single_joint','best_single','joint'),('repeated_joint','repeated','joint'),('standard_benchmark','standard','benchmark')]:
   ref=np.quantile(np.array(draws[a])-draws[b],[.025,.975]);np.testing.assert_allclose(got['intervals'][key],ref,rtol=0,atol=1e-14)
  save('bootstrap_oracle.json',got)
 def test_bootstrap_undefined_ratio_and_unbalanced_rejection(self):
  g=np.repeat(np.arange(3),7);y=np.tile(np.arange(7),3);q=np.full((21,7),1/7);pred={n:q.copy() for n in ['standard','joint','best_single','repeated','benchmark']}
  got=bootstrap(y,pred,g,C);self.assertIsNone(got['K_interval_conditional']);self.assertEqual(got['K_undefined_fraction'],1);self.assertIsNone(got['gate']['K'])
  with self.assertRaises(ValueError):bootstrap(y[:-1],{k:v[:-1] for k,v in pred.items()},g[:-1],C)
 def test_decision_truth_table(self):
  records=[]
  for standard,single,repeated,retention,literature in itertools.product([False,True],repeat=5):
   losses={'standard':1.,'joint':.5 if standard else .95,'best_single':.7,'repeated':.8,'benchmark':.4 if retention else .1}
   ci={'standard_joint':[.01,.2],'single_joint':[.01 if single else 0,.2],'repeated_joint':[.01 if repeated else 0,.2],'standard_benchmark':[.01,.2]}
   got=gate(losses,ci,literature);expected=standard and single and repeated and retention
   self.assertEqual(got['computational_pass'],expected);self.assertEqual(got['G2_pass'],expected and literature)
   # Extra diagnostic successes are outside the gate interface and cannot rescue it.
   losses.update(nonlinear_joint=0,SD=0,SC10=0,DC10=0);self.assertEqual(gate(losses,ci,literature),got)
   records.append({'inputs':[standard,single,repeated,retention,literature],'result':got})
  save('decision_truth_table.json',records)
