"""Evaluation engine. No scientific fits are permitted by the packaged CLI."""
import warnings
import numpy as np
from .features import DIMS

def fold_map(groups,seed,nfold):
    ids=np.unique(groups);perm=np.random.default_rng(seed).permutation(ids)
    return {int(g):i%nfold for i,g in enumerate(perm)}

def probabilities(p):
    p=np.asarray(p,float)
    if p.ndim!=2 or p.shape[1]!=7 or not np.isfinite(p).all() or np.any(p<0) or not np.allclose(p.sum(1),1):raise ValueError('invalid classifier output')
    q=np.maximum(p,1e-6);return q/q.sum(1,keepdims=True)

def row_loss(y,p):
    y=np.asarray(y)
    if not np.issubdtype(y.dtype,np.integer) or np.any((y<0)|(y>6)) or len(y)!=len(p):raise ValueError('labels')
    return -np.log(probabilities(p)[np.arange(len(y)),y])

def balanced_loss(y,p):
    losses=row_loss(y,p)
    if set(y)!={0,1,2,3,4,5,6}:raise ValueError('missing class')
    return float(np.mean([losses[y==k].mean() for k in range(7)]))

def estimator(kind,value,seed):
    from sklearn.pipeline import make_pipeline
    from sklearn.preprocessing import StandardScaler
    from sklearn.linear_model import LogisticRegression
    from sklearn.ensemble import RandomForestClassifier
    if kind=='logistic':return make_pipeline(StandardScaler(),LogisticRegression(C=value,solver='lbfgs',penalty='l2',tol=1e-8,max_iter=50000,fit_intercept=True))
    return RandomForestClassifier(n_estimators=500,criterion='gini',bootstrap=True,max_depth=None,max_features=1.,class_weight=None,n_jobs=1,min_samples_leaf=value,random_state=seed)

def choose(options,X,y,groups,inner,seed,fit_context=None):
    """Input contains OUTER TRAINING ROWS ONLY."""
    from sklearn.exceptions import ConvergenceWarning
    best=None;records=[]
    for feature,kind,value in options:
        q=np.empty((len(y),7))
        for fold in range(4):
            va=np.array([inner[int(g)]==fold for g in groups]);tr=~va
            if set(y[tr])!=set(range(7)) or set(y[va])!=set(range(7)):raise ValueError('missing inner class')
            e=estimator(kind,value,seed)
            with warnings.catch_warnings():
                warnings.simplefilter('error',ConvergenceWarning)
                RECOVERY_FIT(e,X[feature][tr],y[tr],dict(fit_context or {},phase='inner',inner_fold=fold,feature=feature,kind=kind,value=value))
            q[va]=e.predict_proba(X[feature][va])
        score=balanced_loss(y,q);records.append(dict(feature=feature,kind=kind,value=value,loss=score))
        # Options ordered by declared tie preference; strict improvement beyond tolerance.
        if best is None or score<best[0]-1e-8:best=(score,feature,kind,value)
    return best,records

def evaluate(X,y,groups,c):
    from sklearn.exceptions import ConvergenceWarning
    if set(X)!=set(DIMS):raise ValueError('feature set whitelist')
    y=np.asarray(y);groups=np.asarray(groups)
    for name,dim in DIMS.items():
        if X[name].shape!=(len(y),dim) or not np.isfinite(X[name]).all():raise ValueError('feature schema')
    outer=fold_map(groups,c['split_seed'],5);names=list(DIMS)+['best_single','nonlinear_joint','benchmark']
    out={k:np.empty((len(y),7)) for k in names};audit=[]
    for fold in range(5):
        te=np.array([outer[int(g)]==fold for g in groups]);tr=~te
        if set(y[tr])!=set(range(7)) or set(y[te])!=set(range(7)):raise ValueError('missing outer class')
        inner=fold_map(groups[tr],c['inner_seed']+fold,4);xt={k:v[tr] for k,v in X.items()}
        for name in names:
            if name=='best_single':opts=[(f,'logistic',v) for f in ['S','D','C10'] for v in c['C_grid']]
            elif name=='nonlinear_joint':opts=[('joint','forest',v) for v in sorted(c['leaf_grid'],reverse=True)]
            elif name=='benchmark':opts=[('broader','logistic',v) for v in c['C_grid']]+[('broader','forest',v) for v in sorted(c['leaf_grid'],reverse=True)]
            else:opts=[(name,'logistic',v) for v in c['C_grid']]
            best,records=choose(opts,xt,y[tr],groups[tr],inner,c['forest_seed']+fold,dict(outer_fold=fold,output=name));_,f,kind,value=best;e=estimator(kind,value,c['forest_seed']+fold)
            with warnings.catch_warnings():
                warnings.simplefilter('error',ConvergenceWarning)
                RECOVERY_FIT(e,X[f][tr],y[tr],dict(phase='outer_refit',outer_fold=fold,output=name,inner_fold=None,feature=f,kind=kind,value=value))
            out[name][te]=e.predict_proba(X[f][te]);audit.append(dict(fold=fold,name=name,chosen=[f,kind,value],inner_scores=records))
    return out,audit,outer

def gate(losses,intervals,literature=False):
    s,j,b,r,u=[losses[k] for k in ['standard','joint','best_single','repeated','benchmark']]
    R=(s-j)/s if s>0 else None;K=(s-j)/(s-u) if s>u else None
    checks={'standard':R is not None and R>=.10 and intervals['standard_joint'][0]>0,'single':intervals['single_joint'][0]>0,'repeated':intervals['repeated_joint'][0]>0,'retention':K is not None and K>=.70 and intervals['standard_benchmark'][0]>0}
    return dict(R=R,K=K,conditions=checks,computational_pass=all(checks.values()),G2_pass=all(checks.values()) and literature,literature_pass=literature,stage_B_authorized=False)

def bootstrap(y,pred,groups,c):
    y=np.asarray(y);groups=np.asarray(groups);ids=np.unique(groups);names=list(pred)
    # Equal class/group/replicate weights; reject incomplete factorial design.
    cube=[];count=None
    for name in names:
        loss=row_loss(y,pred[name]);a=[]
        for g in ids:
            cell=[]
            for k in range(7):
                mask=(groups==g)&(y==k);nc=int(mask.sum())
                if nc==0 or (count is not None and nc!=count):raise ValueError('unbalanced/missing group class')
                count=nc;cell.append(loss[mask].mean())
            a.append(np.mean(cell))
        cube.append(a)
    cube=np.array(cube);r=np.random.default_rng(c['bootstrap_seed']);ix=r.integers(0,len(ids),(c['bootstrap_resamples'],len(ids)));draws=cube[:,ix].mean(2);point=dict(zip(names,cube.mean(1).tolist()));d=dict(zip(names,draws))
    contrasts={'standard_joint':d['standard']-d['joint'],'single_joint':d['best_single']-d['joint'],'repeated_joint':d['repeated']-d['joint'],'standard_benchmark':d['standard']-d['benchmark']}
    intervals={k:np.quantile(v,[.025,.975]).tolist() for k,v in contrasts.items()}
    den=d['standard']-d['benchmark'];valid=den>0;k=(d['standard'][valid]-d['joint'][valid])/den[valid]
    return dict(losses=point,intervals=intervals,R_interval=np.quantile((d['standard']-d['joint'])/d['standard'],[.025,.975]).tolist(),K_interval_conditional=np.quantile(k,[.025,.975]).tolist() if len(k) else None,K_undefined_fraction=float((~valid).mean()),conditional_on_fitted_predictions=True,gate=gate(point,intervals))
