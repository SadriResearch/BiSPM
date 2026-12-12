import json
from pathlib import Path
import numpy as np
from .evaluation import row_loss

def write_json_new(path,obj):
    # Exclusive create; accepted results can never be overwritten by this helper.
    with Path(path).open('x') as f:json.dump(obj,f,indent=2,allow_nan=False)

def descriptive(y,pred,groups,regions=None):
    y=np.asarray(y);groups=np.asarray(groups);out={}
    for name,p in pred.items():
        loss=row_loss(y,p);choice=np.asarray(p).argmax(1);cm=np.zeros((7,7),int)
        np.add.at(cm,(y,choice),1);tot=cm.sum(1);norm=np.divide(cm,tot[:,None],out=np.zeros((7,7),float),where=tot[:,None]>0)
        out[name]={'per_class_loss':{str(k):float(loss[y==k].mean()) if (y==k).any() else None for k in range(7)},'confusion_counts':cm.tolist(),'confusion_row_normalized':norm.tolist(),'balanced_accuracy':float(np.diag(norm).mean()) if np.all(tot>0) else None,'regions':{}}
        for region,mask in (regions or {}).items():
            mask=np.asarray(mask,bool)
            if mask.shape!=y.shape:raise ValueError('region shape')
            out[name]['regions'][region]={'datasets':int(mask.sum()),'groups':int(len(np.unique(groups[mask]))),'class_counts':{str(k):int((mask&(y==k)).sum()) for k in range(7)},'composition_weighted_loss':float(loss[mask].mean()) if mask.any() else None,'within_class_loss':{str(k):float(loss[mask&(y==k)].mean()) if (mask&(y==k)).any() else None for k in range(7)},'seven_class_balanced_claim':False}
    return out
