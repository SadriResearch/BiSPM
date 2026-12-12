"""Descriptive saved-prediction audit. Never simulates or fits classifiers."""
import argparse,json,hashlib
from pathlib import Path
import numpy as np

def main():
 p=argparse.ArgumentParser();p.add_argument('--results',type=Path,required=True);p.add_argument('--out',type=Path,required=True);a=p.parse_args();a.out.mkdir(parents=True,exist_ok=False)
 root=a.results;complete=json.loads((root/'RECOVERY_COMPLETE.json').read_text())
 for n,h in complete['files_sha256'].items():
  if hashlib.sha256((root/n).read_bytes()).hexdigest()!=h:raise ValueError('Hash mismatch '+n)
 result={'scope':'exploratory descriptive analysis of saved out-of-fold predictions; frozen gate unchanged; no refits','bootstrap_resamples':5000,'bootstrap_seed':20261011,'intervals':'paired canonical-group percentile 95%; conditional on fitted predictions; pointwise, not multiplicity adjusted','source_completion_sha256':hashlib.sha256((root/'RECOVERY_COMPLETE.json').read_bytes()).hexdigest(),'modes':{}}
 for mode in ['heterogeneous','homogeneous']:
  dest=root/mode;conf=json.loads((dest/'CONFUSION.json').read_text());classes=conf['class_order']
  with np.load(dest/'behavioral_features.npz',allow_pickle=False) as z:y=z['y'];groups=z['groups']
  with np.load(dest/'predictions.npz',allow_pickle=False) as z:pred=dict(z)
  ids=np.unique(groups);loss={};byclass={};acc={}
  for n,q in pred.items():
   if q.shape!=(len(y),7) or not np.isfinite(q).all():raise ValueError('Prediction schema')
   q=np.maximum(q,1e-6);q=q/q.sum(1,keepdims=True);loss[n]=-np.log(q[np.arange(len(y)),y]);byclass[n]=[float(loss[n][y==k].mean()) for k in range(7)]
   m=np.zeros((7,7),int);np.add.at(m,(y,np.argmax(pred[n],axis=1)),1)
   if m.tolist()!=conf['counts'][n]:raise ValueError('Confusion mismatch')
   acc[n]=dict(accuracy=float(np.trace(m)/m.sum()),recall=(m.diagonal()/m.sum(1)).tolist())
  rng=np.random.default_rng(20261011);ix=rng.integers(0,len(ids),(5000,len(ids)))
  ablations={}
  for n,removed in [('SD','C10'),('SC10','D'),('DC10','S')]:
   delta=loss[n]-loss['joint'];group=np.array([delta[groups==g].mean() for g in ids]);ci=np.quantile(group[ix].mean(1),[.025,.975]);ablations[removed]=dict(comparator=n,loss_increase=float(delta.mean()),interval=ci.tolist(),per_class=[float(delta[y==k].mean()) for k in range(7)])
  gap=np.array(byclass['joint'])-np.array(byclass['benchmark']);total=float(gap.mean())
  cm=np.array(conf['counts']['joint']);bm=np.array(conf['counts']['benchmark']);pairs=[]
  for i in range(7):
   for j in range(i+1,7):pairs.append(dict(pair=[classes[i],classes[j]],joint_errors=int(cm[i,j]+cm[j,i]),benchmark_errors=int(bm[i,j]+bm[j,i])))
  pairs.sort(key=lambda x:x['joint_errors'],reverse=True)
  audit=json.loads((dest/'FIT_AUDIT.json').read_text());choices={n:[x['chosen'] for x in audit if x['name']==n] for n in ['best_single','joint','benchmark']}
  result['modes'][mode]=dict(rows=len(y),groups=len(ids),class_order=classes,per_class_loss=byclass,classification=acc,ablations=ablations,benchmark_gap=total,benchmark_gap_by_class=gap.tolist(),benchmark_gap_contribution=(gap/7).tolist(),benchmark_gap_share=(gap/(7*total)).tolist(),confusion_pairs=pairs,joint_total_errors=int(cm.sum()-np.trace(cm)),benchmark_total_errors=int(bm.sum()-np.trace(bm)),choices=choices)
 (a.out/'ANALYSIS.json').write_text(json.dumps(result,indent=2,allow_nan=False)+'\n')
 print(json.dumps({mode:{k:v[k] for k in ['ablations','benchmark_gap_by_class','benchmark_gap_share','confusion_pairs','choices']} for mode,v in result['modes'].items()},indent=2))
if __name__=='__main__':main()
