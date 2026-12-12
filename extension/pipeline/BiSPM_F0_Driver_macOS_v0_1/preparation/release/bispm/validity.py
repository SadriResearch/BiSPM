"""Reference aggregation; preserves legacy criteria without resolving new A1 scope."""
import numpy as np

def legacy_bootstrap(c,rows):
    # Port of archived study.bootstrap_report. Input rows carry vector-level means.
    uniform=[r for r in rows if r['category']=='uniform'];results=[];spread=[]
    keys=sorted(set((r['mode'],r['model'],r['arm'],r['phase'],r['metric']) for r in uniform if (r['metric'] in {'accuracy','crossing'} or (r['metric']=='selective_episode' and r['model'] in {'M3','M3b','M4'} and r['arm'].startswith('relearn')))))
    seeds={mode:np.random.default_rng(c['bootstrap_seeds'][mode]) for mode in [0,1]}
    for mode,model,arm,phase,metric in keys:
        vals=np.array([r['mean'] for r in uniform if (r['mode'],r['model'],r['arm'],r['phase'],r['metric'])==(mode,model,arm,phase,metric)])
        if not len(vals):raise ValueError('missing cell')
        ix=seeds[mode].integers(0,len(vals),(c['bootstrap_resamples'],len(vals)));boots=vals[ix].mean(axis=1)
        threshold=c['accuracy_minimum'] if metric=='accuracy' else c['crossing_minimum'] if metric=='crossing' else c['feasible_episode_minimum']
        lower=float(np.quantile(boots,.05))
        results.append(dict(mode=mode,model=model,arm=arm,phase=phase,metric=metric,vectors=len(vals),mean=float(vals.mean()),lower_one_sided_95=lower,threshold=threshold,passed=bool(lower>=threshold)))
    for mode in [0,1]:
        for arm in ['isolated_B','isolated_C']:
            means=[]
            for model in c['models']:
                v=np.array([r['mean'] for r in uniform if r['mode']==mode and r['model']==model and r['arm']==arm and r['metric']=='accuracy'])
                if not len(v):raise ValueError('missing isolated cell')
                ix=seeds[mode].integers(0,len(v),(c['bootstrap_resamples'],len(v)));means.append(v[ix].mean(1))
            upper=float(np.quantile(np.ptp(np.array(means),axis=0),.95));spread.append(dict(mode=mode,arm=arm,upper_95_spread=upper,threshold=c['baseline_spread_maximum'],passed=bool(upper<=c['baseline_spread_maximum'])))
    return {'reference_results':results,'reference_spread':spread,'new_A1_adjudication':None,'reason':'A1 scope unresolved before freeze; no silent legacy criterion removal'}
