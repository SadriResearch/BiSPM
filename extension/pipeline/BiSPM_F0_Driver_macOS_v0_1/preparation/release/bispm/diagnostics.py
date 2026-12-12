import numpy as np
from .measurement import ratio

def window(trace,p,phase_target):
    if not trace:raise ValueError('missing required window')
    k=1-phase_target;n=len(p['theta_d']);a=np.stack([t['activity'][:,k] for t in trace],1)
    po=np.stack([t['potentiation'][:,k] for t in trace],1);de=np.stack([t['depression'][:,k] for t in trace],1)
    w0=trace[0]['before']['weights'];w1=trace[-1]['after']['weights']
    if a.shape!=(n,len(trace)) or not all(np.isfinite(v).all() for v in [a,po,de,w0,w1]):raise ValueError('corrupt window')
    occ=((a>=p['theta_d'][:,None])&(a<p['theta_p'][:,None])).mean(1);pot=(a>=p['theta_p'][:,None]).mean(1);actual=(de>0).sum(1);dw=w1[:,k]-w0[:,k]
    return [dict(participant=i,events=len(trace),ltd_interval_occupancy=float(occ[i]),potentiation_occupancy=float(pot[i]),actual_ltd_updates=int(actual[i]),actual_ltd_frequency=ratio(actual[i],len(trace)),conditional_ltd_decrement=ratio(de[i].sum(),actual[i]),cumulative_potentiation=float(po[i].sum()),cumulative_ltd=float(de[i].sum()),net_competitor_change=float(dw[i]),target_change=float(w1[i,phase_target]-w0[i,phase_target]),gap_start=float(w0[i,phase_target]-w0[i,k]),gap_end=float(w1[i,phase_target]-w1[i,k]),selective=bool(occ[i]>=.05 and pot[i]<=.5 and dw[i]<0 and actual[i]>0)) for i in range(n)]

def fixed_windows(latent,target):
    if len(latent['interference'])!=20 or len(latent['relearn'])!=100:raise ValueError('required schedule incomplete')
    result={'interference':window(latent['interference'],latent['parameters'],1-target),'relearn_full':window(latent['relearn'],latent['parameters'],target)}
    for start in range(0,100,20):result[f'relearn_{start+1}_{start+20}']=window(latent['relearn'][start:start+20],latent['parameters'],target)
    return result

def legacy_degenerate(model,p,ltd_occupancy,net_ab_change):
    """v0.3 predicates, capacity spelling mapped; aggregation NOT adjudicated."""
    param=((model in ('M2','M4') and p['decay']<.005) or (model=='M3b' and p['pbg']<.05) or (model=='M5' and p['capacity']>1.55) or (model=='M6' and p['phi']<.05))
    behavior=model in ('M3','M3b','M4') and (ltd_occupancy<.05 or net_ab_change>=0)
    return bool(param or behavior)
