"""Saved-data A0 audit and original full-phase A3 reference selection.

Does not generate observations, fit classifiers or replace historical results.
"""
import numpy as np
from .acquisition import (validate_reference_rows, select_a1_i, reference_rows)
from .validity import legacy_bootstrap
from .regions import indexed_dataset, _trace, LTD
from .measurement import check_counts, first_crossing


def select_a3_reference(c, reference):
    """24 cells, full interference/relearning phases, repeat 0; no window search."""
    want = {(h, m, 'relearn_'+d, phase) for h in (0, 1)
            for m in c['models'] if m in LTD for d in 'BC'
            for phase in ('interference', 'relearning')}
    found = {}
    for r in reference['reference_results']:
        if r['metric'] != 'selective_episode':
            continue
        key = (r['mode'], r['model'], r['arm'], r['phase'])
        if key not in want or key in found or r['vectors'] != c['base_draws']:
            raise ValueError('A3 reference cell coverage')
        for name in ('mean', 'lower_one_sided_95'):
            value = r[name]
            if isinstance(value, bool) or not np.isfinite(value) or not 0 <= value <= 1:
                raise ValueError('A3 reference value')
        found[key] = {**r, 'threshold': c['feasible_episode_minimum'],
                      'passed': bool(r['lower_one_sided_95'] >= c['feasible_episode_minimum'])}
    if set(found) != want or not want:
        raise ValueError('missing A3 reference cells')
    return dict(name='A3 original full-phase reference', repeat=0,
                cells=[found[k] for k in sorted(found)],
                passed=all(r['passed'] for r in found.values()),
                current_eligibility_gate=False, stage_B_authorized=False,
                interpretation='minimum feasibility reference, not a universal learning requirement')


def reconcile_reference(c, rows):
    checked = validate_reference_rows(c, rows)
    reference = legacy_bootstrap(c, checked)  # Full 108-cell order and RNG consumption.
    return {'legacy_reference': reference, 'A1_I': select_a1_i(c, reference),
            'A3_reference': select_a3_reference(c, reference),
            'stage_B_authorized': False}


def _bounded(a, shape, tol, label):
    a = np.asarray(a)
    if a.shape != shape or a.dtype.kind not in 'fiu' or not np.isfinite(a).all():
        raise ValueError('invalid '+label)
    if np.any((a < -tol) | (a > 1+tol)):
        raise ValueError('unbounded '+label)
    return a


def _state(s, n, events, ticks, c):
    if set(s) != {'weights', 'matches', 'events', 'ticks'}:
        raise ValueError('state schema')
    for k in ('weights', 'matches'):
        _bounded(s[k], (n, 2), c['bounds_tolerance'], k)
    if type(s['events']) is not int or type(s['ticks']) is not int:
        raise ValueError('state counters')
    if s['events'] != events or s['ticks'] != ticks:
        raise ValueError('state chronology')


def audit_saved_dataset(behavior, latent, base, c, meta):
    """Strict audit of fields actually exported by protocol.generate_dataset.

No inference of a complete runtime A0 pass from a finite saved-field subset.
Pre-clip noisy activity, first acquisition and isolated trajectories, retention
context states, and readout logits/probabilities are not in this archive schema.
"""
    if set(behavior) != set('BC') or set(latent) != set('BC'):
        raise ValueError('direction schema')
    n = c['participants']; tol = c['bounds_tolerance']
    indexed_dataset(latent, base, c, meta)  # shared parameters, phase checkpoints, domains
    count_blocks = 0; state_events = 0; retention_ticks = 0
    for d in 'BC':
        b, l = behavior[d], latent[d]
        if set(b) != {'endpoints', 'naive', 'relearn'}:
            raise ValueError('behavioral whitelist')
        if set(l) != {'parameters', 'interference', 'relearn', 'naive', 'retention', 'isolated_counts'}:
            raise ValueError('latent schema')
        for name, shape in [('endpoints', (n, 5, 3)), ('naive', (n, 10, 3)), ('relearn', (n, 10, 3))]:
            check_counts(b[name], shape)
            count_blocks += int(np.prod(shape[:-1]))
        check_counts(l['isolated_counts'], (n, 3)); count_blocks += n
        # Naive branch is fresh, with no opposing training.
        for name, events, offset in [('interference', 20, 20), ('relearn', 100, 40), ('naive', 100, 0)]:
            trace = l[name]; _trace(trace, n, events, tol)
            for j, t in enumerate(trace):
                if set(t) != {'before', 'after', 'activity', 'potentiation', 'depression', 'extra_change'}:
                    raise ValueError('training trace schema')
                _state(t['before'], n, offset+j, 0, c)
                _state(t['after'], n, offset+j+1, 0, c)
                extra = np.asarray(t['extra_change'])
                if extra.shape != (n, 2) or not np.isfinite(extra).all():
                    raise ValueError('extra operation')
                predicted = t['before']['weights'] + t['potentiation'] - t['depression'] + extra
                if not np.allclose(predicted, t['after']['weights'], atol=tol, rtol=0):
                    raise ValueError('weight increment reconciliation')
            state_events += events*n
        fresh = l['naive'][0]['before']
        if not np.all(fresh['weights'] == c['initial_weight']) or not np.all(fresh['matches'] == c['initial_match']):
            raise ValueError('naive branch not fresh')
        if set(l['retention']) != {'none', 'similar', 'dissimilar'}:
            raise ValueError('retention conditions')
        checkpoint = l['interference'][-1]['after']['weights']
        for condition, trace in l['retention'].items():
            if len(trace) != c['retention_ticks']:
                raise ValueError('retention schedule')
            previous = checkpoint
            for t in trace:
                if set(t) != {'foreground_eligible', 'background_eligible', 'weights_before', 'weights_after'}:
                    raise ValueError('retention trace schema')
                for f in ('foreground_eligible', 'background_eligible'):
                    a = np.asarray(t[f])
                    if a.shape != (n,) or a.dtype.kind != 'b':
                        raise ValueError('eligibility flags')
                if not np.all(t['foreground_eligible'] == (condition != 'none')):
                    raise ValueError('foreground schedule')
                if meta['model'] != 'M3b' and np.any(t['background_eligible']):
                    raise ValueError('background in ineligible class')
                for f in ('weights_before', 'weights_after'):
                    _bounded(t[f], (n, 2), tol, f)
                if not np.array_equal(previous, t['weights_before']):
                    raise ValueError('retention branch continuity')
                previous = t['weights_after']
            retention_ticks += len(trace)*n
    return dict(saved_fields_passed=True, full_runtime_A0_pass=None,
                participant_training_events=state_events,
                participant_retention_ticks=retention_ticks,
                response_blocks=count_blocks, categorical_responses=count_blocks*20,
                runtime_evidence='not inferred from saved fields', stage_B_authorized=False,
                unavailable_runtime_checks=['pre-clip activity', 'first acquisition trajectory',
                    'isolated acquisition trajectory', 'retention context states',
                    'readout state invariance and conditional probabilities'])


def derive_saved_dataset(behavior, latent, base, c, meta):
    """Rebuild all stored diagnostics from source fields; no feature separation."""
    audit = audit_saved_dataset(behavior, latent, base, c, meta)
    crossing = {}
    for d in 'BC':
        crossing[d] = {}
        for arm in ('naive', 'relearn'):
            y, delta = first_crossing(behavior[d][arm][:, :, 0])
            crossing[d][arm] = {'Y': y.tolist(), 'delta': delta.tolist()}
    return dict(A0_saved=audit, reference_rows=reference_rows(behavior, latent, base, c, meta),
                windows=indexed_dataset(latent, base, c, meta), crossing=crossing)
