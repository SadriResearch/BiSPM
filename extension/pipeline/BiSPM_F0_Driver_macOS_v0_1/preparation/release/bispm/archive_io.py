"""Lossless dataset archives and unit-boundary replay, with no scientific CLI.

The producer is an explicit callback. Software tests supply fabricated data.
A committed unit is reused only after content, provenance and schema validation.
Incomplete units are replayed from their keyed dataset stream origin; there is
no claim of resuming halfway through an event or retaining a live model object.
"""
from copy import deepcopy
import base64
import hashlib
import json
import os
from pathlib import Path
import tempfile
import zipfile
import numpy as np
from .reconciliation import derive_saved_dataset, reconcile_reference
from .regions import MODELS, vector_fractions
from .features import build_sets

SCHEMA = 'BiSPM saved dataset archive 0.5.5'
PARTS = ('behavior.json', 'latent.json', 'base.json', 'heterogeneity.json', 'derived.json', 'metadata.json')


def _encode(x):
    if isinstance(x, np.ndarray):
        if x.dtype.kind not in 'biuf' or not np.isfinite(x).all():
            raise ValueError('only finite numeric or boolean arrays are supported')
        a = np.ascontiguousarray(x)
        return {'type': 'array', 'dtype': a.dtype.str, 'shape': list(x.shape),
                'bytes': base64.b64encode(a.tobytes()).decode('ascii')}
    if isinstance(x, np.generic):
        return _encode(x.item())
    if type(x) is dict:
        if not all(type(k) is str for k in x):
            raise ValueError('string dictionary keys required')
        return {'type': 'dict', 'items': [[k, _encode(x[k])] for k in sorted(x)]}
    if type(x) is list:
        return {'type': 'list', 'items': [_encode(v) for v in x]}
    if x is None or type(x) in (bool, int, str) or (type(x) is float and np.isfinite(x)):
        return {'type': 'scalar', 'value': x}
    raise ValueError('unsupported or nonfinite archive value')


def _decode(x):
    if not isinstance(x, dict) or 'type' not in x:
        raise ValueError('malformed archive tree')
    if x['type'] == 'array':
        if set(x) != {'type', 'dtype', 'shape', 'bytes'}:
            raise ValueError('array fields')
        dtype = np.dtype(x['dtype']); shape = x['shape']
        if dtype.kind not in 'biuf' or not isinstance(shape, list) or not all(type(v) is int and v >= 0 for v in shape):
            raise ValueError('array dtype or shape')
        data = base64.b64decode(x['bytes'], validate=True)
        size = 1
        for v in shape: size *= v
        if len(data) != size*dtype.itemsize:
            raise ValueError('array byte count')
        a = np.frombuffer(data, dtype=dtype).copy().reshape(shape)
        if not np.isfinite(a).all(): raise ValueError('nonfinite array')
        return a
    if x['type'] == 'scalar' and set(x) == {'type', 'value'}:
        v = x['value']
        if v is None or type(v) in (bool, int, str) or (type(v) is float and np.isfinite(v)):
            return v
        raise ValueError('scalar type')
    if x['type'] == 'list' and set(x) == {'type', 'items'}:
        return [_decode(v) for v in x['items']]
    if x['type'] == 'dict' and set(x) == {'type', 'items'}:
        out = {}
        for k, v in x['items']:
            if type(k) is not str or k in out: raise ValueError('duplicate dictionary key')
            out[k] = _decode(v)
        return out
    raise ValueError('unknown archive encoding')


def dumps(x):
    return json.dumps(_encode(x), sort_keys=True, separators=(',', ':'), allow_nan=False).encode('utf-8')


def loads(data):
    def pairs(items):
        out = {}
        for k, v in items:
            if k in out: raise ValueError('duplicate JSON key')
            out[k] = v
        return out
    return _decode(json.loads(data, object_pairs_hook=pairs))


def digest(data): return hashlib.sha256(data).hexdigest()


def _commit(path, data):
    """Atomic exclusive publication. A crash cannot make a partial target valid."""
    path = Path(path); path.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp = tempfile.mkstemp(prefix='.pending-', dir=path.parent)
    try:
        with os.fdopen(fd, 'wb') as f:
            f.write(data); f.flush(); os.fsync(f.fileno())
        os.link(tmp, path)  # EEXIST instead of overwriting an earlier record.
    finally:
        Path(tmp).unlink(missing_ok=True)


def dataset_key(meta):
    if set(meta) != {'model', 'mode', 'base_draw', 'repeat'}:
        raise ValueError('dataset key schema')
    if meta['model'] not in MODELS or meta['mode'] not in ('homogeneous', 'heterogeneous'):
        raise ValueError('dataset key class or mode')
    if any(type(meta[k]) is not int or meta[k] < 0 for k in ('base_draw', 'repeat')):
        raise ValueError('dataset key index')
    return '{}_{}_g{:04d}_r{:02d}'.format(meta['model'], meta['mode'], meta['base_draw'], meta['repeat'])


def plan(c):
    if tuple(c['models']) != MODELS:
        raise ValueError('declared seven-class order required')
    if any(type(c[k]) is not int or c[k] <= 0 for k in ('base_draws', 'repeats', 'participants')):
        raise ValueError('plan dimensions')
    return [dict(model=m, mode=h, base_draw=g, repeat=r)
            for h in ('homogeneous', 'heterogeneous') for g in range(c['base_draws'])
            for m in c['models'] for r in range(c['repeats'])]


def binding(c, bases, provenance):
    """Caller supplies current source/document/lock digests and environment.

These bindings establish replay identity, not authorization or a scientific freeze.
"""
    if len(bases) != c['base_draws']:
        raise ValueError('base draw count')
    if set(provenance) != {'sha256', 'environment', 'producer_id'}:
        raise ValueError('provenance schema')
    if not provenance['sha256'] or not provenance['environment'] or not provenance['producer_id']:
        raise ValueError('empty provenance')
    for value in provenance['sha256'].values():
        if type(value) is not str or len(value) != 64 or any(v not in '0123456789abcdef' for v in value):
            raise ValueError('provenance hash')
    for b in bases:
        if set(b) != set(c['domains']): raise ValueError('base parameter schema')
        for k, (lo, hi) in c['domains'].items():
            if type(b[k]) not in (int, float) or not np.isfinite(b[k]) or not lo <= b[k] <= hi:
                raise ValueError('base parameter domain')
    return dict(schema=SCHEMA, config=deepcopy(c), bases=deepcopy(bases),
                provenance=deepcopy(provenance), plan=plan(c), stage_B_authorized=False,
                restart_boundary='complete dataset; interrupted dataset replayed from origin',
                scientific_freeze=False)


def _heterogeneity(rows, latent, c):
    if len(rows) != len(c['domains']): raise ValueError('heterogeneity coverage')
    seen = set()
    for row in rows:
        if set(row) != {'parameter', 'mean', 'realized_cv', 'lower_clip_fraction', 'upper_clip_fraction'}:
            raise ValueError('heterogeneity schema')
        k = row['parameter']
        if k not in c['domains'] or k in seen: raise ValueError('heterogeneity parameter')
        seen.add(k); a = latent['B']['parameters'][k]
        mean = float(a.mean()); cv = float(a.std(ddof=1)/mean)
        if not all(np.isfinite(row[f]) for f in ('mean', 'realized_cv', 'lower_clip_fraction', 'upper_clip_fraction')):
            raise ValueError('heterogeneity value')
        if abs(row['mean']-mean) > 1e-12 or abs(row['realized_cv']-cv) > 1e-12:
            raise ValueError('heterogeneity reconciliation')
        if not 0 <= row['lower_clip_fraction'] <= 1 or not 0 <= row['upper_clip_fraction'] <= 1 or row['lower_clip_fraction']+row['upper_clip_fraction'] > 1:
            raise ValueError('clipping fraction')


def write_unit(path, record, c, binding_hash):
    if set(record) != {'behavior', 'latent', 'base', 'heterogeneity', 'metadata'}:
        raise ValueError('unit schema')
    meta = record['metadata']; dataset_key(meta)
    _heterogeneity(record['heterogeneity'], record['latent'], c)
    derived = derive_saved_dataset(record['behavior'], record['latent'], record['base'], c, meta)
    values = {**record, 'derived': derived}
    parts = {name: dumps(values[name[:-5]]) for name in PARTS}
    manifest = dict(schema=SCHEMA, binding_sha256=binding_hash, metadata=meta,
                    sha256={k: digest(v) for k, v in parts.items()})
    import io
    output = io.BytesIO()
    with zipfile.ZipFile(output, 'w', compression=zipfile.ZIP_DEFLATED) as z:
        for name, data in [*parts.items(), ('MANIFEST.json', dumps(manifest))]:
            info = zipfile.ZipInfo(name, (1980, 1, 1, 0, 0, 0))
            info.compress_type = zipfile.ZIP_DEFLATED
            z.writestr(info, data)
    _commit(path, output.getvalue())
    return derived


def _parts(path, expected_binding):
    with zipfile.ZipFile(path) as z:
        expected = set(PARTS) | {'MANIFEST.json'}
        if len(z.namelist()) != len(expected) or set(z.namelist()) != expected:
            raise ValueError('archive members')
        manifest = loads(z.read('MANIFEST.json'))
        if set(manifest) != {'schema', 'binding_sha256', 'metadata', 'sha256'} or manifest['schema'] != SCHEMA or manifest['binding_sha256'] != expected_binding:
            raise ValueError('archive identity')
        if set(manifest['sha256']) != set(PARTS): raise ValueError('archive hash coverage')
        parts = {k: z.read(k) for k in PARTS}
        if any(digest(v) != manifest['sha256'][k] for k, v in parts.items()):
            raise ValueError('archive content hash')
    meta = loads(parts['metadata.json']); dataset_key(meta)
    if meta != manifest['metadata']: raise ValueError('metadata mismatch')
    return parts, meta


def read_unit(path, c, expected_binding, expected_meta=None):
    parts, meta = _parts(path, expected_binding)
    if expected_meta is not None and meta != expected_meta: raise ValueError('wrong dataset')
    out = {k[:-5]: loads(v) for k, v in parts.items()}
    _heterogeneity(out['heterogeneity'], out['latent'], c)
    derived = derive_saved_dataset(out['behavior'], out['latent'], out['base'], c, meta)
    if dumps(derived) != dumps(out['derived']): raise ValueError('derived data mismatch')
    return out


def behavioral_features(path, c, expected_binding, expected_meta):
    """Behavior-only access: no decoded latent data, exact probabilities or weights."""
    parts, meta = _parts(path, expected_binding)
    if meta != expected_meta: raise ValueError('wrong behavioral row identity')
    b = loads(parts['behavior.json'])
    return meta, build_sets(b, c['participants'])


def run_units(root, c, bases, provenance, producer, max_new=None):
    """Internal callable orchestration, tested only with fabricated producers.

Producer signature: (base, config, metadata) -> behavior, latent, heterogeneity.
It must start each dataset from its keyed stream origin. No global RNG is used
by this coordinator. Existing complete units are validated and never regenerated.
"""
    root = Path(root); ident = binding(c, bases, provenance); encoded = dumps(ident)
    root.mkdir(parents=True, exist_ok=True); ident_path = root/'IDENTITY.json'
    if ident_path.exists():
        if ident_path.read_bytes() != encoded: raise ValueError('resume identity changed')
    else:
        if any(root.iterdir()): raise ValueError('nonempty archive without identity')
        _commit(ident_path, encoded)
    bh = digest(encoded); units = root/'units'; units.mkdir(exist_ok=True)
    wanted = {dataset_key(m)+'.zip' for m in ident['plan']}
    if any(p.name not in wanted and not p.name.startswith('.pending-') for p in units.iterdir()):
        raise ValueError('unplanned archive unit')
    if max_new is not None and (type(max_new) is not int or max_new < 0): raise ValueError('max_new')
    made = reused = 0
    for meta in ident['plan']:
        dest = units/(dataset_key(meta)+'.zip'); base = bases[meta['base_draw']]
        if dest.exists():
            r = read_unit(dest, c, bh, meta)
            if dumps(r['base']) != dumps(base): raise ValueError('base draw mismatch')
            reused += 1
            continue
        if max_new is not None and made >= max_new: continue
        b, l, h = producer(deepcopy(base), deepcopy(c), deepcopy(meta))
        write_unit(dest, dict(behavior=b, latent=l, heterogeneity=h, base=base, metadata=meta), c, bh)
        made += 1
    complete = made+reused == len(ident['plan'])
    return dict(complete=complete, expected=len(ident['plan']), created=made, reused=reused,
                missing=len(ident['plan'])-made-reused, binding_sha256=bh,
                full_runtime_A0_pass=None, stage_B_authorized=False)


def collect_complete(root, c, bases, provenance):
    """Reject partial archives, then reconstruct reference and indexed summaries.

No feature construction, classifier fit, stress inference or Stage B decision.
"""
    root = Path(root); ident = binding(c, bases, provenance); encoded = dumps(ident)
    if (root/'IDENTITY.json').read_bytes() != encoded: raise ValueError('collection identity changed')
    bh = digest(encoded); rows = []; windows = []; vector_rows = []; audited = 0; active_group = None
    expected = {dataset_key(m)+'.zip' for m in ident['plan']}
    present = {p.name for p in (root/'units').iterdir() if not p.name.startswith('.pending-')}
    if present != expected: raise ValueError('incomplete or unexpected unit set')
    for meta in ident['plan']:
        r = read_unit(root/'units'/(dataset_key(meta)+'.zip'), c, bh, meta)
        if dumps(r['base']) != dumps(bases[meta['base_draw']]): raise ValueError('base mismatch')
        if meta['repeat'] == 0:
            rows.extend(r['derived']['reference_rows'])
        group = (meta['mode'], meta['base_draw'], meta['model'])
        if active_group is not None and group != active_group:
            vector_rows.extend(vector_fractions(windows, c)); windows = []
        active_group = group
        # Keep participant details in per-unit files, not in a corpus-sized list.
        windows.extend({k: v for k, v in row.items() if k != 'participants'}
                       for row in r['derived']['windows'])
        audited += 1
    if windows: vector_rows.extend(vector_fractions(windows, c))
    return dict(reference=reconcile_reference(c, rows),
                indexed_vector_fractions=vector_rows,
                A0_saved_units=audited, saved_fields_passed=True,
                full_runtime_A0_pass=None, expected_units=len(ident['plan']),
                stage_B_authorized=False, stress_coverage='not represented by this uniform archive')
