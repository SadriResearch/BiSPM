import argparse,json,hashlib,platform
from pathlib import Path
import numpy as np

def main():
 a=argparse.ArgumentParser();a.add_argument('--results',type=Path,required=True);a.add_argument('--out',type=Path,required=True);v=a.parse_args();v.out.mkdir(parents=True,exist_ok=False)
 cm=json.loads((v.results/'RECOVERY_COMPLETE.json').read_text())
 for n,h in cm['files_sha256'].items():
  if hashlib.sha256((v.results/n).read_bytes()).hexdigest()!=h:raise ValueError(n)
 result={'scope':'exploratory saved-prediction fractional-region localization; no refitting; gate unchanged','environment':{'python':platform.python_version(),'numpy':np.__version__,'platform':platform.platform()},'seed':20261011,'resamples':5000,'source_completion_sha256':hashlib.sha256((v.results/'RECOVERY_COMPLETE.json').read_bytes()).hexdigest(),'modes':{}}
 for mode in ['heterogeneous','homogeneous']:
  p=v.results/mode;keys=[tuple(k) for k in json.loads((p/'ROW_KEYS.json').read_text())];windows=json.loads((p/'INDEXED_WINDOWS.json').read_text())
  with np.load(p/'behavioral_features.npz') as f:y=f['y'];g=f['groups']
  with np.load(p/'predictions.npz') as f:
   losses={}
   for name in ['joint','benchmark']:
    q=np.maximum(f[name],1e-6);q=q/q.sum(1,keepdims=True);losses[name]=-np.log(q[np.arange(len(y)),y])
  idx={k:i for i,k in enumerate(keys)};assert len(idx)==len(keys);gap=losses['joint']-losses['benchmark'];rows={}
  for r in windows:
   if r['model'] not in ['M4','M5']:continue
   key=(r['model'],r['base_draw'],r['repeat']);i=idx[key]
   sk=(r['model'],r['direction'],r['window']);slot=rows.setdefault(sk,{})
   if key in slot:raise ValueError('duplicate')
   assert r['denominator']==60
   for flag in ['P','B','U']:
    q=r['q'+flag];n=r['numerators'][flag]
    if q is not None:assert 0<=q<=1 and abs(q-n/60)<1e-12
    else:assert flag=='B' and r['model']=='M5' and n is None
   slot[key]=(i,r)
  draw=np.random.default_rng(20261011).integers(0,256,(5000,256));models={}
  for model in ['M4','M5']:
   ii=np.array([i for i,k in enumerate(keys) if k[0]==model]);gg=gap[ii];groupg=np.array([gg[g[ii]==j].mean() for j in range(256)])
   models[model]={'datasets':len(ii),'groups':256,'gap':float(gg.mean()),'positive_gap_groups':int((groupg>0).sum()),'group_gap_quantiles':np.quantile(groupg,[0,.25,.5,.75,1]).tolist(),'regions':[]}
  for (model,direction,window),slot in sorted(rows.items()):
   kk=sorted(slot,key=lambda k:(k[1],k[2]));assert len(kk)==2560 and {(k[1],k[2]) for k in kk}=={(g,r) for g in range(256) for r in range(10)}
   ii=np.array([slot[k][0] for k in kk]);delta=gap[ii]
   for flag in ['P','B','U']:
    qs=[slot[k][1]['q'+flag] for k in kk]
    if qs[0] is None:continue
    q=np.array(qs);parts={};points=[]
    for name,w in [('flag',q),('complement',1-q)]:
     sw=float(w.sum());num=(w*delta).reshape(256,10).sum(1);den=w.reshape(256,10).sum(1);bn=num[draw].sum(1);bd=den[draw].sum(1);ok=bd>0
     parts[name]={'effective_dataset_weight':sw,'participant_count':int(round(sw*60)),'positive_weight_datasets':int((w>0).sum()),'contributing_groups':int((den>0).sum()),'gap':float(np.sum(w*delta)/sw) if sw else None,'gap_interval':np.quantile(bn[ok]/bd[ok],[.025,.975]).tolist() if ok.any() else None,'undefined_bootstrap_fraction':float((~ok).mean()),'contribution_to_class_gap':float(np.mean(w*delta))}
     points.append((bn,bd))
    b0,d0=points[0];b1,d1=points[1];valid=(d0>0)&(d1>0);diff=b0[valid]/d0[valid]-b1[valid]/d1[valid]
    assert abs(sum(x['contribution_to_class_gap'] for x in parts.values())-delta.mean())<1e-12
    models[model]['regions'].append({'direction':direction,'window':window,'flag':flag,'mean_fraction':float(q.mean()),'parts':parts,'flag_minus_complement_interval':np.quantile(diff,[.025,.975]).tolist() if len(diff) else None})
  result['modes'][mode]=models
 (v.out/'ANALYSIS.json').write_text(json.dumps(result,indent=2,allow_nan=False)+'\n')
 for mode,models in result['modes'].items():
  for m,r in models.items():
   print(mode,m,'gap',r['gap'],'positive groups',r['positive_gap_groups'],'quartiles',r['group_gap_quantiles'])
   for x in r['regions']:
    if x['window'] in ['interference','relearn_1_20','relearn_81_100'] and (m=='M4' or (x['direction']=='B' and x['flag']=='P')):
     print(x['direction'],x['window'],x['flag'],round(x['mean_fraction'],4),[(k,round(z['gap'],5) if z['gap'] is not None else None,round(z['contribution_to_class_gap'],5)) for k,z in x['parts'].items()])
if __name__=='__main__':main()
