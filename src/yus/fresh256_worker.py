"""Score-only child for a separately approved fresh256 phase. Never trains."""
import argparse
from dataclasses import asdict
import json
import hashlib
import math
from pathlib import Path
import resource
import sys
import time

from .fresh256_runtime import FreshProfile, FreshRouter
from .runtime import decide_from_scores, normalize_options, TIE_TOLERANCE


def metrics(cases, score_rows, profile):
    by = {r['id']: r['scores'] for r in score_rows}; rows = []
    counts = dict(supported=0, known_none=0, forced_correct=0, correct_accepted=0,
                  wrong_supported_accepted=0, supported_refused=0, known_none_accepted=0,
                  known_none_refused=0, ties=0, errors=0)
    if len(by) != len(cases): raise ValueError('Score coverage differs')
    for c in cases:
        opts = normalize_options(c['options']); scores = by[c['id']]
        if set(scores) != {o.id for o in opts}: raise ValueError('Complete menu score mismatch')
        d = decide_from_scores(opts, [scores[o.id] for o in opts], profile)
        valid = c['valid_option_ids']; tie = d.margin <= TIE_TOLERANCE
        counts['ties'] += int(tie)
        if valid:
            counts['supported'] += 1
            counts['forced_correct'] += int(d.forced_choice_id in valid and not tie)
            counts['correct_accepted'] += int(d.choice_id in valid)
            counts['wrong_supported_accepted'] += int(d.choice_id is not None and d.choice_id not in valid)
            counts['supported_refused'] += int(d.choice_id is None)
        else:
            counts['known_none'] += 1
            counts['known_none_accepted'] += int(d.choice_id is not None)
            counts['known_none_refused'] += int(d.choice_id is None)
        rows.append({'id': c['id'], 'menu_id': c['menu_id'], 'family': c['family'],
                     'valid_option_ids': valid, **d.to_dict()})
    return {'counts': counts, 'rows': rows}


def rss_bytes():
    value = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    return int(value if sys.platform == 'darwin' else value * 1024)


def main():
    parser = argparse.ArgumentParser(); parser.add_argument('--job', required=True); parser.add_argument('--output', required=True)
    args = parser.parse_args(); output = Path(args.output)
    if output.exists(): raise FileExistsError('No overwrite/retry')
    job = json.loads(Path(args.job).read_text()); mode = job['mode']
    root = Path(__file__).resolve().parents[2]
    approval = json.loads((root/'research/fresh256-long-only-v1/model-execution-review.json').read_text())
    relative = 'src/yus/fresh256_worker.py'
    if (approval['status'] != 'approved_phase1_score_and_calibration_cost_only' or
        approval['code_sha256'][relative] != hashlib.sha256(Path(__file__).read_bytes()).hexdigest()):
        raise ValueError('Exact model-phase approval required')
    plan_path = root/'research/fresh256-long-only-v1/phase1-plan.json'
    if approval['plan_sha256'] != hashlib.sha256(plan_path.read_bytes()).hexdigest():
        raise ValueError('Phase plan changed')
    plan = json.loads(plan_path.read_text())
    for path, expected in {**plan['files_sha256'], **approval['code_sha256']}.items():
        if hashlib.sha256((root/path).read_bytes()).hexdigest() != expected:
            raise ValueError('Approved file changed: '+path)
    if job['protocol_sha256'] != plan['protocol_sha256'] or job['device'] != 'mps':
        raise ValueError('Job identity/device differs')
    folder = root/'research/fresh256-long-only-v1'
    if mode != 'score' and not job.get('profile'):
        raise ValueError('Fresh profile required before model load')
    if mode == 'score':
        cal_cases = json.loads((folder/'targets-calibration.json').read_text())['cases']
        if job.get('profile') is None:
            expected_cases = cal_cases
        else:
            expected_cases = json.loads((folder/'targets-development.json').read_text())['cases']
        if job['cases'] != expected_cases: raise ValueError('Unapproved score cases')
    elif mode == 'compatibility':
        if job['cases'] != json.loads((folder/'targets-mechanism.json').read_text())['cases']:
            raise ValueError('Unapproved compatibility cases')
    elif job['fixture'] != json.loads((folder/'phase1-calibration-cost-fixture.json').read_text()):
        raise ValueError('Unapproved calibration cost fixture')
    if mode == 'calibration_cost' and job['repetitions'] != 30:
        raise ValueError('Fixed30 timing repetitions required')
    if job.get('profile') is not None:
        cal_path = Path(job['calibration_result_path'])
        if hashlib.sha256(cal_path.read_bytes()).hexdigest() != job['profile']['calibration_sha256']:
            raise ValueError('Fresh calibration binding differs')
        cal_rows = {r['id']:r['scores'] for r in json.loads(cal_path.read_text())['scores']}
        cal_cases = json.loads((folder/'targets-calibration.json').read_text())['cases']
        if set(cal_rows) != {c['id'] for c in cal_cases}: raise ValueError('Calibration coverage differs')
        none_tops = [max(cal_rows[c['id']].values()) for c in cal_cases if not c['valid_option_ids']]
        if len(none_tops) != 8 or job['profile']['threshold'] != math.nextafter(max(none_tops), math.inf):
            raise ValueError('No threshold transfer or retuning')
    if mode not in {'score', 'calibration_cost', 'cold', 'compatibility'}: raise ValueError('Score-only modes required')
    import torch
    torch.set_num_threads(1); torch.set_num_interop_threads(1)
    profile = FreshProfile(**job['profile']) if job.get('profile') else None
    load_start = time.perf_counter_ns()
    router = FreshRouter(job['protocol_sha256'], profile, device=job['device'])
    router.sync()
    load_ms = (time.perf_counter_ns()-load_start)/1e6
    result = {'mode': mode, 'model': router.describe(), 'load_ms': load_ms, 'model_trained': False}
    if result['model']['parameters'] != 22713216 or result['model']['parameter_bytes'] != 90852864:
        raise ValueError('Original frozen encoder only')
    if mode == 'score':
        scores = []
        for c in job['cases']:
            scores.append({'id': c['id'], 'scores': router.score(c['request'], c['options'])})
        result['scores'] = scores
        if profile is not None: result['quality'] = metrics(job['cases'], scores, profile)
    elif mode == 'compatibility':
        if profile is None: raise ValueError('Fresh threshold required')
        small = FreshRouter(job['protocol_sha256'], option_limit=48, _backend=router.backend)
        rows = []
        for c in job['cases']:
            a = small.score(c['request'], c['options']); b = router.score(c['request'], c['options'])
            opts = normalize_options(c['options'])
            da = decide_from_scores(opts, [a[o.id] for o in opts], profile)
            db = decide_from_scores(opts, [b[o.id] for o in opts], profile)
            error = max(abs(a[k]-b[k]) for k in a)
            rows.append({'id': c['id'], 'max_score_error': error,
                         'same_decision': (da.choice_id, da.reason, da.forced_choice_id) == (db.choice_id, db.reason, db.forced_choice_id)})
        result['checks'] = rows
        result['passed'] = all(r['max_score_error'] <= 1e-5 and r['same_decision'] for r in rows)
    else:
        if profile is None: raise ValueError('Fresh profile required')
        fixture = job['fixture']; request = fixture['request']; base = fixture['base']; alt = fixture['alternate']
        if len(base) != 2 or len(alt) != 2 or set(o['text'] for o in base) & set(o['text'] for o in alt):
            raise ValueError('Exact disjoint calibration fixture required')
        router.sync(); start = time.perf_counter_ns()
        first_json = router.decide_json(request, base); router.sync()
        first_ms = (time.perf_counter_ns()-start)/1e6
        result.update(first_decision_ms=first_ms,
                      launch_to_first_response_ms=(time.perf_counter_ns()-job['launch_ns'])/1e6,
                      first_response_bytes=len(first_json.encode()))
        if mode == 'calibration_cost':
            timings = {}; setup = {}
            one_changed = [alt[0], base[1]]
            for condition, options in [('first_empty_cache', base), ('cached', base),
                                       ('one_changed', one_changed), ('all_changed', alt)]:
                rows = []; prep = []
                for _ in range(job['repetitions']):
                    router.clear_cache()
                    if condition != 'first_empty_cache':
                        router.sync(); t = time.perf_counter_ns(); router.prepare(base); router.sync()
                        prep.append((time.perf_counter_ns()-t)/1e6)
                    router.sync(); t = time.perf_counter_ns()
                    rendered = router.decide_json(request, options); router.sync()
                    rows.append((time.perf_counter_ns()-t)/1e6)
                    if not rendered: raise ValueError('Missing serialized handler result')
                timings[condition] = rows; setup[condition] = prep
            result['timings_ms'] = timings; result['separately_reported_prepare_ms'] = setup
            result['scope'] = 'Fixed two-option calibration fixtures only. No heldout query or 4/8-option/cache-pressure qualification.'
        result['cache_counters'] = {'hits': router.hits, 'misses': router.misses, 'retained_entries': len(router.cache)}
    result['peak_process_rss_bytes'] = rss_bytes()
    if str(router.backend.model.device).startswith('mps'):
        result['device_memory_end_snapshot'] = {'tensor_bytes': torch.mps.current_allocated_memory(),
            'driver_bytes': torch.mps.driver_allocated_memory(), 'note': 'End snapshot, not a measured device peak; overlaps RSS.'}
    result['model_after'] = router.describe()
    with output.open('x') as f: json.dump(result, f, indent=2, allow_nan=False); f.write('\n')


if __name__ == '__main__': main()
