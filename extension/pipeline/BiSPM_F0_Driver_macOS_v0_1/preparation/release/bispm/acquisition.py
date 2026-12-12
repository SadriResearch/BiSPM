"""Accepted 0.5.4 A1-I adapter; consumes saved observations, never simulates."""
import numpy as np
from .validity import legacy_bootstrap
from .measurement import check_counts, first_crossing
from .regions import indexed_dataset

MODES={'homogeneous':0,'heterogeneous':1}
LTD={'M3','M3b','M4'}

def expected_cells(c):
    cells=set()
    for mode in (0,1):
        for model in c['models']:
            for d in 'BC':
                cells.add((mode,model,'isolated_'+d,'all','accuracy'))
                for arm in ('naive_'+d,'relearn_'+d):
                    cells.add((mode,model,arm,'all','crossing'))
                if model in LTD:
                    for phase in ('interference','relearning'):
                        cells.add((mode,model,'relearn_'+d,phase,'selective_episode'))
    return cells

def reference_rows(behavior,latent,base,c,meta):
    """One repeat's sufficient legacy-bootstrap rows; target counts are column 0."""
    windows=indexed_dataset(latent,base,c,meta)
    if set(behavior)!=set('BC'):raise ValueError('directions')
    n=c['participants'];rows=[]
    def add(arm,phase,metric,mean):
        rows.append(dict(category='uniform',mode=MODES[meta['mode']],model=meta['model'],
                         vector=meta['base_draw'],repeat=meta['repeat'],participants=n,
                         arm=arm,phase=phase,metric=metric,mean=float(mean)))
    for d in 'BC':
        if set(behavior[d])!={'endpoints','naive','relearn'}:raise ValueError('behavior whitelist')
        check_counts(behavior[d]['endpoints'],(n,5,3))
        iso=check_counts(latent[d]['isolated_counts'],(n,3))
        add('isolated_'+d,'all','accuracy',(iso[:,0]/20).mean())
        for arm in ('naive','relearn'):
            counts=check_counts(behavior[d][arm],(n,10,3))
            add(arm+'_'+d,'all','crossing',first_crossing(counts[:,:,0])[1].mean())
        if meta['model'] in LTD:
            for label,phase in [('interference','interference'),('relearn_full','relearning')]:
                w=next(r for r in windows if r['direction']==d and r['window']==label)
                add('relearn_'+d,phase,'selective_episode',w['qS'])
    return rows

def validate_reference_rows(c,rows):
    """Select repeat 0 by index; fail on incomplete or duplicated canonical cells."""
    expected={(cell,g) for cell in expected_cells(c) for g in range(c['base_draws'])}
    found={}
    for r in rows:
        if r.get('category')!='uniform':raise ValueError('stress summaries must be supplied separately')
        rep=r.get('repeat')
        if type(rep) is not int or not 0<=rep<c['repeats']:raise ValueError('repeat')
        if rep!=0:continue
        try:
            cell=tuple(r[k] for k in ('mode','model','arm','phase','metric'));g=r['vector']
            if type(g) is not int or type(r['mode']) is not int:raise ValueError('integer IDs')
            key=(cell,g);v=r['mean']
            if key not in expected or key in found:raise ValueError('unexpected or duplicate cell')
            if r['participants']!=c['participants'] or isinstance(v,bool) or not np.isfinite(v) or not 0<=v<=1:raise ValueError('malformed summary')
        except (KeyError,TypeError) as e:raise ValueError('malformed summary') from e
        found[key]=dict(r)
    if set(found)!=expected:raise ValueError('missing reference cells')
    # Within every cell legacy_bootstrap receives ascending canonical vector IDs.
    return [found[k] for k in sorted(found)]

def select_a1_i(c,reference):
    """Select after full reference calculation; ignore reference pass booleans."""
    want={(mode,m,'isolated_'+d) for mode in (0,1) for m in c['models'] for d in 'BC'}
    acc={};spread={}
    for r in reference['reference_results']:
        if r['metric']!='accuracy' or not r['arm'].startswith('isolated_'):continue
        key=(r['mode'],r['model'],r['arm'])
        if key not in want or key in acc or r['phase']!='all':raise ValueError('isolated reference schema')
        if r['vectors']!=c['base_draws'] or not np.isfinite(r['lower_one_sided_95']) or not 0<=r['lower_one_sided_95']<=1:raise ValueError('isolated bound')
        acc[key]={**r,'passed':bool(r['lower_one_sided_95']>=c['accuracy_minimum'])}
    swant={(mode,'isolated_'+d) for mode in (0,1) for d in 'BC'}
    for r in reference['reference_spread']:
        key=(r['mode'],r['arm'])
        if key not in swant or key in spread or not np.isfinite(r['upper_95_spread']) or not 0<=r['upper_95_spread']<=1:raise ValueError('spread reference schema')
        spread[key]={**r,'passed':bool(r['upper_95_spread']<=c['baseline_spread_maximum'])}
    if set(acc)!=want or set(spread)!=swant:raise ValueError('missing A1-I reference cells')
    return dict(name='A1-I',repeat=0,accuracy=list(acc.values()),spread=list(spread.values()),
                passed=all(r['passed'] for r in [*acc.values(),*spread.values()]),
                stage_B_authorized=False,naive_crossing_required=False)

def adjudicate_a1_i(c,rows):
    checked=validate_reference_rows(c,rows)
    reference=legacy_bootstrap(c,checked)  # Historical function and RNG call order unchanged.
    return {'legacy_reference':reference,'A1_I':select_a1_i(c,reference),
            'reference_scope':'legacy calculations retained; new A1-I selected separately',
            'class_spread_resampling':'independent by class despite shared canonical coordinates'}
