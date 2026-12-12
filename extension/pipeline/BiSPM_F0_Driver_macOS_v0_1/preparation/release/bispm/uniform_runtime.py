"""Atomic uniform archive/receipt bundles. No public scientific entry point.

The producer is supplied explicitly. Fabricated evidence can be collected for
software tests but cannot satisfy an instrumented-runtime claim. Evidence kind
is an assertion by the producer, not cryptographic authentication.
"""
from copy import deepcopy
import io
from pathlib import Path
import tempfile
import uuid
import zipfile
from . import archive_io as ar
from .runtime_audit import validate_receipt
from .regions import vector_fractions
from .reconciliation import reconcile_reference

SCHEMA='BiSPM uniform runtime collection 0.5.7'
KINDS=('fabricated_fixture','instrumented_runtime')


def binding(c,bases,provenance,evidence_kind):
    if evidence_kind not in KINDS:raise ValueError('explicit evidence kind required')
    out=ar.binding(c,bases,provenance)
    out.update(schema=SCHEMA,required_evidence_kind=evidence_kind)
    return out


def receipt_identity(c,base,meta):
    return dict(**meta,namespace=None,config_sha256=ar.digest(ar.dumps(c)),base_sha256=ar.digest(ar.dumps(base)))


def check_receipt(receipt,payload,c,base,meta,kind):
    if kind not in KINDS or receipt.get('evidence_kind')!=kind:raise ValueError('wrong evidence kind')
    validate_receipt(receipt,payload,receipt_identity(c,base,meta))
    if receipt.get('error') is not None:raise ValueError('completed receipt with error')


def _zip(parts):
    buffer=io.BytesIO()
    with zipfile.ZipFile(buffer,'w') as z:
        for name,data in parts.items():
            i=zipfile.ZipInfo(name,(1980,1,1,0,0,0));i.compress_type=zipfile.ZIP_DEFLATED;z.writestr(i,data)
    return buffer.getvalue()


def write_unit(path,payload,receipt,c,base,meta,bh,kind):
    check_receipt(receipt,payload,c,base,meta,kind)
    b,l,h=payload
    # Preserve the earlier archive implementation; publish only the OUTER unit.
    with tempfile.TemporaryDirectory() as td:
        inner=Path(td)/'dataset.zip'
        ar.write_unit(inner,dict(behavior=b,latent=l,heterogeneity=h,base=base,metadata=meta),c,bh)
        parts={'dataset.zip':inner.read_bytes(),'runtime.json':ar.dumps(receipt)}
    manifest=dict(schema=SCHEMA,binding_sha256=bh,metadata=meta,evidence_kind=kind,
                  sha256={k:ar.digest(v) for k,v in parts.items()})
    parts['MANIFEST.json']=ar.dumps(manifest)
    ar._commit(path,_zip(parts))


def _parts(path,bh,meta,kind):
    with zipfile.ZipFile(path) as z:
        if len(z.namelist())!=3 or set(z.namelist())!={'dataset.zip','runtime.json','MANIFEST.json'}:raise ValueError('outer members')
        m=ar.loads(z.read('MANIFEST.json'))
        if set(m)!={'schema','binding_sha256','metadata','evidence_kind','sha256'}:raise ValueError('manifest schema')
        if (m['schema'],m['binding_sha256'],m['metadata'],m['evidence_kind'])!=(SCHEMA,bh,meta,kind):raise ValueError('outer identity')
        if set(m['sha256'])!={'dataset.zip','runtime.json'}:raise ValueError('hash coverage')
        parts={k:z.read(k) for k in m['sha256']}
        if any(ar.digest(v)!=m['sha256'][k] for k,v in parts.items()):raise ValueError('outer hash')
    return parts


def read_unit(path,c,base,meta,bh,kind):
    parts=_parts(path,bh,meta,kind)
    with tempfile.TemporaryDirectory() as td:
        inner=Path(td)/'dataset.zip';inner.write_bytes(parts['dataset.zip'])
        r=ar.read_unit(inner,c,bh,meta)
    if ar.dumps(r['base'])!=ar.dumps(base):raise ValueError('base mismatch')
    receipt=ar.loads(parts['runtime.json'])
    check_receipt(receipt,[r['behavior'],r['latent'],r['heterogeneity']],c,base,meta,kind)
    return r,receipt


def behavioral_features(path,c,base,meta,bh,kind):
    """Validate receipt privately; return ONLY metadata and sampled-count features.

Unlike the legacy behavior-only decoder, integrity validation here decodes latent
fields internally. No latent arrays, receipts or exact probabilities are returned.
"""
    r,_=read_unit(path,c,base,meta,bh,kind)
    return deepcopy(meta),ar.build_sets(r['behavior'],c['participants'])


def _open(root,c,bases,provenance,kind,create=False):
    root=Path(root);ident=binding(c,bases,provenance,kind);data=ar.dumps(ident);ip=root/'UNIFORM_IDENTITY.json'
    if create:
        root.mkdir(parents=True,exist_ok=True)
        if not ip.exists():
            if any(root.iterdir()):raise ValueError('nonempty unbound root')
            ar._commit(ip,data)
    if ip.read_bytes()!=data:raise ValueError('collection identity changed')
    units=root/'units'
    if create:units.mkdir(exist_ok=True)
    wanted={ar.dataset_key(m)+'.zip' for m in ident['plan']}
    present={p.name for p in units.iterdir() if not p.name.startswith('.pending-')}
    if present-wanted:raise ValueError('unexpected units')
    return root,ident,ar.digest(data),wanted,present


def run_units(root,c,bases,provenance,producer,*,evidence_kind,max_new=None):
    """Explicit producer(base,config,meta) -> (payload,receipt); no default run."""
    if max_new is not None and (type(max_new) is not int or max_new<0):raise ValueError('max_new')
    root,ident,bh,wanted,present=_open(root,c,bases,provenance,evidence_kind,True)
    made=reused=0
    for meta in ident['plan']:
        path=root/'units'/(ar.dataset_key(meta)+'.zip');base=bases[meta['base_draw']]
        if path.exists():read_unit(path,c,base,meta,bh,evidence_kind);reused+=1;continue
        if max_new is not None and made>=max_new:continue
        try:
            payload,receipt=producer(deepcopy(base),deepcopy(c),deepcopy(meta))
            write_unit(path,payload,receipt,c,base,meta,bh,evidence_kind)
        except BaseException as exc:
            failure=dict(metadata=meta,binding_sha256=bh,error=type(exc).__name__,
                         runtime=getattr(exc,'bispm_runtime_receipt',None),
                         full_runtime_A0_pass=False,stage_B_authorized=False)
            ar._commit(root/('FAILURE_'+ar.dataset_key(meta)+'_'+uuid.uuid4().hex+'.json'),ar.dumps(failure))
            raise
        made+=1
    complete=made+reused==len(wanted)
    return dict(complete=complete,expected_units=len(wanted),created=made,reused=reused,missing=len(wanted)-made-reused,
                evidence_kind=evidence_kind,full_runtime_A0_pass=(True if complete and evidence_kind=='instrumented_runtime' else None),
                recorded_failure_attempts=len(list(root.glob('FAILURE_*.json'))),stage_B_authorized=False)


def collect_complete(root,c,bases,provenance,*,evidence_kind):
    root,ident,bh,wanted,present=_open(root,c,bases,provenance,evidence_kind)
    if present!=wanted:raise ValueError('incomplete uniform collection')
    rows=[];windows=[];vectors=[];group=None;operations=0;counts={}
    for meta in ident['plan']:
        r,receipt=read_unit(root/'units'/(ar.dataset_key(meta)+'.zip'),c,bases[meta['base_draw']],meta,bh,evidence_kind)
        if meta['repeat']==0:rows.extend(r['derived']['reference_rows'])
        g=(meta['mode'],meta['base_draw'],meta['model'])
        if group is not None and g!=group:vectors.extend(vector_fractions(windows,c));windows=[]
        group=g;windows.extend({k:v for k,v in row.items() if k!='participants'} for row in r['derived']['windows'])
        operations+=receipt['completed_operations']
        for k,v in receipt['counts'].items():counts[k]=counts.get(k,0)+v
    if windows:vectors.extend(vector_fractions(windows,c))
    return dict(reference=reconcile_reference(c,rows),indexed_vector_fractions=vectors,
                expected_units=len(wanted),validated_receipts=len(wanted),completed_operations=operations,observer_counts=counts,
                saved_fields_passed=True,evidence_kind=evidence_kind,
                full_runtime_A0_pass=(True if evidence_kind=='instrumented_runtime' else None),
                recorded_failure_attempts=len(list(root.glob('FAILURE_*.json'))),stage_B_authorized=False,
                stress_coverage='excluded; separate declared stress collection required',scientific_freeze=False)
