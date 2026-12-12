"""Callable protocol; no import-time or CLI experiment execution."""
from copy import deepcopy
import numpy as np
from . import legacy_model as mo
from .rng import stream,participants
from .measurement import sample_block,equal_state

def fresh(n,c):return dict(weights=np.full((n,2),c['initial_weight']),matches=np.full((n,2),c['initial_match']),events=0,ticks=0)

def generate_dataset(base,c,model,g,repeat,mode):
    """Internal implementation. Public experiment entry points remain disabled."""
    p,het=participants(base,c,model,g,repeat,mode);n=c['participants'];behavior={};latent={}
    def streams(direction,branch,process):return [stream(c['master_seed'],model,g,mode,repeat,i,direction,branch,process) for i in range(n)]
    for target in [0,1]:
        direction='B' if target==0 else 'C'
        def read(st,branch,suppress=False):return sample_block(st,c,streams(direction,branch,'readout'),streams(direction,branch,'category'),target,suppress)
        def train(st,t,events,branch,observe=False):
            ra=streams(direction,branch,'activation');trajectory=[];blocks=[]
            for step in range(events):
                before=deepcopy(st);eps=np.array([r.normal(0,p['sigma'][i]) for i,r in enumerate(ra)])
                w,m,a,po,de,ex=mo.train(st['weights'],st['matches'],t,p,model,eps,c)
                st=dict(weights=w,matches=m,events=st['events']+1,ticks=st['ticks'])
                trajectory.append(dict(before=before,after=deepcopy(st),activity=a,potentiation=po,depression=de,extra_change=ex))
                if observe and (step+1)%10==0:blocks.append(read(st,branch+'_block_'+str(step+1)))
            return st,trajectory,np.stack(blocks,axis=1) if blocks else None
        st,_,_=train(fresh(n,c),target,20,'first')
        st,interference,_=train(st,1-target,20,'interference');checkpoint=deepcopy(st);saved=deepcopy(checkpoint)
        ends=[read(st,'immediate')];ret_diag={}
        for condition,x in [('none',0),('similar',c['similar_input']),('dissimilar',c['dissimilar_input'])]:
            s=deepcopy(checkpoint);ra=streams(direction,condition,'activation');rb=streams(direction,condition,'background_event');re=streams(direction,condition,'background_noise');trace=[]
            for tick in range(12):
                eps=np.array([r.normal(0,p['sigma'][i]) for i,r in enumerate(ra)]);u=np.array([r.random() for r in rb]);bg=np.array([r.normal(0,p['sigma'][i],2) for i,r in enumerate(re)])
                w,m=mo.retention_tick(s['weights'],s['matches'],p,model,x,eps,u,bg,c,original=target)
                trace.append(dict(foreground_eligible=np.full(n,x>0),background_eligible=(u<p['pbg']) if model=='M3b' else np.zeros(n,bool),weights_before=s['weights'].copy(),weights_after=w.copy()))
                s=dict(weights=w,matches=m,events=s['events'],ticks=s['ticks']+1)
            ends.append(read(s,condition));ret_diag[condition]=trace
            if condition=='none':none_state=deepcopy(s)
            equal_state(checkpoint,saved)
        ends.append(read(none_state,'suppressed',True))
        _,relearn,rc=train(deepcopy(checkpoint),target,100,'relearn',True)
        _,naive,nc=train(fresh(n,c),target,100,'naive',True)
        isolated,_,_=train(fresh(n,c),target,20,'isolated')
        behavior[direction]=dict(endpoints=np.stack(ends,axis=1),naive=nc,relearn=rc)
        latent[direction]=dict(interference=interference,relearn=relearn,naive=naive,retention=ret_diag,isolated_counts=read(isolated,'isolated_endpoint'),parameters=p)
        equal_state(checkpoint,saved)
    return behavior,latent,het
