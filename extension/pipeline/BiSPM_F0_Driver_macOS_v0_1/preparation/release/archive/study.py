"""Stage A execution/reporting only. No Stage B features or classifier fitting."""
import csv, hashlib, json, platform, sys, subprocess, shutil, os, time
from datetime import datetime, timezone
from pathlib import Path
import numpy as np
import model as mo
ROOT=Path(__file__).resolve().parent

def sha(path): return hashlib.sha256(Path(path).read_bytes()).hexdigest()
def json_write(path,obj):
    path=Path(path); tmp=path.with_suffix(path.suffix+'.tmp')
    tmp.write_text(json.dumps(obj,indent=2,allow_nan=False)+'\n');tmp.replace(path)
def csv_write(path,rows):
    if not rows: return
    fields=list(dict.fromkeys(k for row in rows for k in row))
    with open(path,'w',newline='') as f:
        w=csv.DictWriter(f,fieldnames=fields);w.writeheader();w.writerows(rows)
def verify_manifest():
    manifest=json.loads((ROOT/'MANIFEST.json').read_text())
    for name,digest in manifest['sha256'].items():
        if sha(ROOT/name)!=digest: raise RuntimeError('Source differs from packaged specification: '+name)
    return manifest

def environment():
    return {'python':sys.version,'numpy':np.__version__,'platform':platform.platform(),
            'pip_freeze':subprocess.check_output([sys.executable,'-m','pip','freeze'],text=True)}

def group_rows(b,d,p,c,model,arm,meta):
    n=c['participants']; target=int(b['target']);rows=[]
    def add(metric,values,phase='all',threshold=None):
        v=np.asarray(values);row={**meta,'arm':arm,'phase':phase,'metric':metric,'mean':float(v.mean()),'participants':n}
        if threshold is not None: row['descriptive_below_threshold']=bool(v.mean()<threshold)
        rows.append(row)
    if arm.startswith('isolated'):
        add('accuracy',b['counts'][:,0,target]/c['responses_per_block'],threshold=c['accuracy_minimum'])
    else:
        add('crossing',1-b['censored'],threshold=c['crossing_minimum']);add('censored',b['censored'])
        correct=b['counts'][:,:,target];passed=correct>=c['correct_per_block']
        t=b['restricted_time'];observed=b['censored']==0
        after=np.arange(1,11)[None,:]*10>t[:,None]
        # Censored participants contribute false to all-participant relapse frequency.
        relapse=(~passed & after).any(axis=1)&observed
        add('relapse_all_participants',relapse)
        add('observed_crossing_fraction',observed)
        add('restricted_time',t)
        # Diagnostic only: two consecutive expected noisy-readout block means >= .85.
        qp=d['probabilities'][...,target].mean(axis=2)>=c['accuracy_minimum']
        add('probability_block_mean_pair_diagnostic', (qp[:,1:]&qp[:,:-1]).any(axis=1))
    intervals=[('whole',0,d['activity'].shape[1],target)]
    if arm.startswith('relearn'):
        intervals=[('interference',20,40,1-target),('relearning',40,140,target)]
    for phase,start,end,phase_target in intervals:
        comp=1-phase_target;a=d['activity'][:,start:end,comp]
        below=(a<p['theta_d'][:,None]).mean(axis=1)
        dep=((a>=p['theta_d'][:,None])&(a<p['theta_p'][:,None])).mean(axis=1)
        above=(a>=p['theta_p'][:,None]).mean(axis=1)
        dw=d['weights'][:,end,comp]-d['weights'][:,start,comp]
        actual=(d['depression'][:,start:end,comp]>0).mean(axis=1)
        selective=(dep>=c['ltd_occupancy_minimum'])&(above<=c['potentiation_occupancy_maximum'])&(dw<0)&(actual>0)
        for metric,v in [('below_fraction',below),('ltd_interval_fraction',dep),('potentiation_fraction',above),
                         ('actual_ltd_fraction',actual),('net_competitor_change',dw),('selective_episode',selective)]: add(metric,v,phase)
        wt=d['weights'][:,start:end+1,phase_target];dif=np.diff(wt,axis=1)
        add('nonmonotonic_target',(dif>c['bounds_tolerance']).any(axis=1)&(dif < -c['bounds_tolerance']).any(axis=1),phase)
        add('sustained_competitor_potentiation',above>=c['descriptive_sustained_potentiation_fraction'],phase)
        add('both_weights_saturated',(d['weights'][:,start:end+1,:]>=1-c['descriptive_saturation_epsilon']).all(axis=2).any(axis=1),phase)
        for j in range(2):add('context_end_'+str(j),d['matches'][:,end,j],phase)
    return rows

def run_vector(c,model,mi,vi,category,base,mode,stress,out):
    stage=int(stress);meta={'model':model,'vector':vi,'mode':mode,'category':category}
    key=f'{model}_{category}_{vi:04d}_h{mode}'
    dest=out/'vectors'/key;done=dest/'DONE.json'
    if done.exists():
        saved=json.loads(done.read_text())
        for name,digest in saved['sha256'].items():
            if sha(dest/name)!=digest:raise RuntimeError('Corrupt checkpoint '+str(dest/name))
        return json.loads((dest/'summary.json').read_text()),json.loads((dest/'heterogeneity.json').read_text())
    dest.mkdir(parents=True,exist_ok=True)
    p,het=mo.participant_parameters(base,c,stage,mi,vi,mode)
    np.savez_compressed(dest/'parameters_diagnostic.npz',**p)
    json_write(dest/'base_parameters.json',base)
    json_write(dest/'stream_keys.json',{'master_seed':c['master_seed'],'stage':stage,'class_index':mi,'vector_index':vi,
      'participant_indices':[0,c['participants']-1],'arms':mo.ARMS,'processes':{'parameter':0,'jitter':1,'activation':2,'background':3,'readout':4,'category':5},
      'mode':mode,'spawn_key_order':['stage','class','vector','participant','arm','process','mode'],
      'note':'Cartesian expansion gives the exact per-participant spawn keys. Parameter draw uses participant/arm/process/mode 0. Jitter uses arm 0/process 1.'})
    rows=[]
    for arm in mo.ARMS:
        b,d=mo.simulate_arm(p,c,model,mi,vi,mode,stage,arm);mo.validate_behavior(b)
        np.savez_compressed(dest/(arm+'_behavior.npz'),**b)
        np.savez_compressed(dest/(arm+'_diagnostic.npz'),**d)
        rows.extend(group_rows(b,d,p,c,model,arm,meta))
    het=[{**meta,**r,'active':r['parameter'] in mo.ACTIVE[model]} for r in het]
    json_write(dest/'summary.json',rows);json_write(dest/'heterogeneity.json',het)
    json_write(done,{'completed_utc':datetime.now(timezone.utc).isoformat(),'sha256':{p.name:sha(p) for p in sorted(dest.iterdir()) if p.is_file() and p.name!='DONE.json'}})
    return rows,het

def controls(c,out):
    rows=[]
    for idx,p in enumerate(c['control_probabilities']):
        r=mo.rng(c,2,0,idx,0,0,5)
        # Direct Bernoulli sampling is exactly categorical correct versus other.
        y=r.random((c['control_sequences'],10,c['responses_per_block']))<p
        correct=y.sum(axis=2);t,cen=mo.crossing(correct,c)
        expected=mo.exact_crossing(p,c);emp=float(np.mean(1-cen))
        row={'probability':p,'single_block_exact':mo.block_success(p,c),'crossing_exact':expected,'crossing_sampled':emp,
             'absolute_error':abs(emp-expected),'pass':bool(abs(emp-expected)<=c['control_error_tolerance'])}
        rows.append(row)
        np.savez_compressed(out/f'control_{idx}.npz',correct=correct,restricted_time=t,censored=cen)
    csv_write(out/'A4_control_calibration.csv',rows)
    return rows

def bootstrap_report(c,rows,out):
    """Independent class parameter draws; resample whole vectors, not participants."""
    uniform=[r for r in rows if r['category']=='uniform'];results=[];spread=[]
    keys=sorted(set((r['mode'],r['model'],r['arm'],r['phase'],r['metric']) for r in uniform if
                   (r['metric'] in {'accuracy','crossing'} or (r['metric']=='selective_episode' and r['model'] in mo.LTD and r['arm'].startswith('relearn')))))
    seeds={mode:np.random.default_rng(c['bootstrap_seeds'][mode]) for mode in [0,1]}
    for mode,model,arm,phase,metric in keys:
        vals=np.array([r['mean'] for r in uniform if (r['mode'],r['model'],r['arm'],r['phase'],r['metric'])==(mode,model,arm,phase,metric)])
        ix=seeds[mode].integers(0,len(vals),(c['bootstrap_resamples'],len(vals)));boots=vals[ix].mean(axis=1)
        threshold=c['accuracy_minimum'] if metric=='accuracy' else c['crossing_minimum'] if metric=='crossing' else c['feasible_episode_minimum']
        lower=float(np.quantile(boots,.05))
        results.append({'mode':mode,'model':model,'arm':arm,'phase':phase,'metric':metric,'vectors':len(vals),
                        'mean':float(vals.mean()),'lower_one_sided_95':lower,'threshold':threshold,'pass':bool(lower>=threshold)})
    for mode in [0,1]:
        for arm in ['isolated_B','isolated_C']:
            means=[]
            for model in c['models']:
                v=np.array([r['mean'] for r in uniform if r['mode']==mode and r['model']==model and r['arm']==arm and r['metric']=='accuracy'])
                ix=seeds[mode].integers(0,len(v),(c['bootstrap_resamples'],len(v)));means.append(v[ix].mean(axis=1))
            upper=float(np.quantile(np.ptp(np.array(means),axis=0),.95))
            spread.append({'mode':mode,'arm':arm,'upper_95_spread':upper,'threshold':c['baseline_spread_maximum'],'pass':bool(upper<=c['baseline_spread_maximum'])})
    csv_write(out/'A1_A3_group_bootstrap.csv',results);csv_write(out/'A1_baseline_matching.csv',spread)
    return results,spread

def stress_report(c,rows,out):
    """Vector-level threshold flags are descriptive; not substituted for domain bootstrap gates."""
    rows=[r for r in rows if r['category']!='uniform'];result=[]
    for model in c['models']:
        cats=sorted({r['category'] for r in rows if r['model']==model})
        for category in cats:
            for arm in mo.ARMS:
                cell=[r for r in rows if r['model']==model and r['category']==category and r['arm']==arm]
                n=len({r['vector'] for r in cell})
                result.append({'model':model,'category':category,'arm':arm,'check':'A0','applicable':True,'vectors_tested':n,'flagged_vectors':0,'flag_fraction':0.,'meaning':'No A0 exception; runtime aborts otherwise'})
                for metric,phase,check,threshold,app in [
                    ('accuracy','all','A1 accuracy',c['accuracy_minimum'],arm.startswith('isolated')),
                    ('crossing','all','A1 naive crossing',c['crossing_minimum'],arm.startswith('naive')),
                    ('crossing','all','A2 relearning',c['crossing_minimum'],arm.startswith('relearn')),
                    ('selective_episode','interference','A3 interference',c['feasible_episode_minimum'],model in mo.LTD and arm.startswith('relearn')),
                    ('selective_episode','relearning','A3 relearning',c['feasible_episode_minimum'],model in mo.LTD and arm.startswith('relearn'))]:
                    v=[r['mean'] for r in cell if r['metric']==metric and r['phase']==phase] if app else []
                    count=sum(x<threshold for x in v)
                    result.append({'model':model,'category':category,'arm':arm,'check':check,'applicable':app,'vectors_tested':len(v),'flagged_vectors':count if app else '',
                      'flag_fraction':count/len(v) if v else '', 'meaning':'Descriptive vector mean below reference; not a group-bootstrap gate' if app else 'Not applicable'})
                for metric in ['nonmonotonic_target','sustained_competitor_potentiation','both_weights_saturated','relapse_all_participants']:
                    subset=[r for r in cell if r['metric']==metric];affected={r['vector'] for r in subset if r['mean']>0};tested={r['vector'] for r in subset}
                    result.append({'model':model,'category':category,'arm':arm,'check':'A4 '+metric,'applicable':bool(tested),'vectors_tested':len(tested),
                        'flagged_vectors':len(affected) if tested else '', 'flag_fraction':len(affected)/len(tested) if tested else '', 'meaning':'At least one participant flagged; descriptive, not failure'})
    csv_write(out/'stress_coverage.csv',result)
    return result

def report(c,rows,het,ctrl,out):
    csv_write(out/'vector_summaries.csv',rows);csv_write(out/'heterogeneity_by_vector.csv',het)
    hr=[]
    for model in c['models']:
        for par in mo.PARAMETERS:
            subset=[r for r in het if r['model']==model and r['parameter']==par]
            for field in ['realized_cv','lower_clip_fraction','upper_clip_fraction']:
                v=np.array([r[field] for r in subset]);hr.append({'model':model,'parameter':par,'active':par in mo.ACTIVE[model], 'metric':field,'vectors':len(v),'mean':float(v.mean()),'p05':float(np.quantile(v,.05)),'p95':float(np.quantile(v,.95))})
    csv_write(out/'heterogeneity_summary.csv',hr)
    gates,spread=bootstrap_report(c,rows,out);stress_report(c,rows,out)
    a1=all(r['pass'] for r in gates if r['metric']=='accuracy' or r['arm'].startswith('naive')) and all(r['pass'] for r in spread)
    a2=all(r['pass'] for r in gates if r['metric']=='crossing' and r['arm'].startswith('relearn'))
    a3=all(r['pass'] for r in gates if r['metric']=='selective_episode')
    result={'status':'Stage A exploratory validity study; no Stage B promotion', 'A0_runtime_checks_passed':True,'A1_pass':a1,'A2_pass':a2,'A3_pass':a3,
        'A4_sampler_calibration_pass':all(r['pass'] for r in ctrl),'stress_disposition':'Written review required; coverage flags are not prevalence estimates',
        'stage_B_authorized':False,'classification_run':False,'source_manifest_sha256':sha(ROOT/'MANIFEST.json')}
    json_write(out/'stage_a_results.json',result)
    lines=['# BiSPM Stage A report','', 'This is an exploratory validity study under specification 0.4.1. No classifier, retention signature or Stage B gate was run.','',
           '| Check | Result |','|---|---|']
    for key in ['A0_runtime_checks_passed','A1_pass','A2_pass','A3_pass','A4_sampler_calibration_pass']:lines.append(f'| {key} | {result[key]} |')
    lines+=['','A0 passes only for a completed exception-free run. A1 includes baseline matching in both heterogeneity modes. A2 concerns relearning usability; failure blocks the low-censoring route. A3 is checked separately in both phases/directions. All domain draws remain included.',
      '', 'Review A1_A3_group_bootstrap.csv, A1_baseline_matching.csv, A4_control_calibration.csv, stress_coverage.csv and heterogeneity_summary.csv. Parameter-vector bootstrap intervals are one-sided 95%, not simultaneous guarantees.',
      '', 'Stress flags need a written disposition. Descriptive vector thresholds are not the domain gates, and differing corner sets prohibit comparing raw or normalized failure fractions as class prevalence. A4 dynamic flags are observations, not automatic failures.',
      '', 'Raw categorical responses and crossing/censor records are in vectors/*/*_behavior.npz. Diagnostic archives contain states, updates, sampled readout probabilities and numerical participant parameters. They are never classifier inputs.',
      '', 'Relearning can reflect competition resolution as well as retained learning. No biological LTD identification or human N=60 discrimination claim follows. No silent calibration, cap extension or removal of unfavorable vectors occurred.',
      '', 'Next: review validity and stress findings. Stage B remains blocked pending a separately frozen specification and any required failure disposition.']
    (out/'REPORT.md').write_text('\n'.join(lines)+'\n')
    return result

def execute(out,resume=False):
    manifest=verify_manifest();c=json.loads((ROOT/'config.json').read_text())
    if np.__version__!='1.26.4':raise RuntimeError('Full run requires numpy 1.26.4; use bash run_stage_a.sh --full')
    if sys.version_info[:2]!=(3,10):raise RuntimeError('Full run requires Python 3.10 as specified; select PYTHON_BIN=python3.10')
    out=Path(out).resolve()
    if out.exists() and not resume:raise RuntimeError('Output already exists; use --resume or a new output directory')
    out.mkdir(parents=True,exist_ok=True);env=environment()
    freeze=out/'FREEZE.json'
    if resume:
        if not freeze.exists():raise RuntimeError('Missing freeze; cannot resume')
        f=json.loads(freeze.read_text())
        if f['manifest_sha256']!=sha(ROOT/'MANIFEST.json') or f['environment']!=env: raise RuntimeError('Source or environment changed; refuse resume')
    else:
        json_write(freeze,{'frozen_before_stage_a_utc':datetime.now(timezone.utc).isoformat(),'manifest_sha256':sha(ROOT/'MANIFEST.json'),
          'manifest':manifest,'environment':env,'scope':'Exploratory Stage A only; no Stage B authorization'})
        shutil.copytree(ROOT,out/'frozen_package',ignore=shutil.ignore_patterns('.venv','__pycache__','results*'),dirs_exist_ok=False)
    rows=[];het=[];jobs=[]
    for mi,m in enumerate(c['models']):
        for stress in [False,True]:
            for vi,cat,base in mo.parameter_vectors(c,m,mi,stress):
                for mode in ([0] if stress else [0,1]):jobs.append((m,mi,vi,cat,base,mode,stress))
    started=time.monotonic()
    try:
        for ji,(m,mi,vi,cat,base,mode,stress) in enumerate(jobs,1):
            rr,hh=run_vector(c,m,mi,vi,cat,base,mode,stress,out);rows.extend(rr);het.extend(hh)
            if ji==1 or ji%10==0 or ji==len(jobs):
                print(f'[{ji}/{len(jobs)}] {m} {cat} vector={vi} heterogeneity={mode}; elapsed {(time.monotonic()-started)/60:.1f} min',flush=True)
        ctrl=controls(c,out)
        print('Simulations complete. Computing grouped bootstrap and report...',flush=True)
        result=report(c,rows,het,ctrl,out)
        print(json.dumps(result,indent=2));print('Completed:',out/'REPORT.md',flush=True)
    except BaseException as e:
        json_write(out/'INTERRUPTED.json',{'utc':datetime.now(timezone.utc).isoformat(),'type':type(e).__name__,'message':str(e),
          'status':'Incomplete; no validity pass. Resume only with identical source and environment.'})
        raise
    (out/'INTERRUPTED.json').unlink(missing_ok=True)
