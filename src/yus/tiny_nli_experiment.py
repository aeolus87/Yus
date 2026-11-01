"""One frozen pretrained comparison; no fitting, model menu or rescue runs."""
import argparse
from dataclasses import asdict
import importlib.metadata
import json
import math
import os
from pathlib import Path
import resource
import sys
import time

import numpy as np

from . import nli_runtime as nli
from . import runtime
from . import runtime_acceptance as previous
from . import tiny_nli_data as data_module
from .adequacy_data import canonical
from .benchmark import digest, write_new
from .projector_data import read, sha

ROOT = Path('benchmarks/runs/tiny-nli-v1')
FREEZE = Path('benchmarks/models/tiny-nli-v1-freeze.json')
BRIEF = Path('benchmarks/TINY_NLI_V1_BRIEF.md')
DATA = data_module.DATA
BACKENDS = ('minilm', 'nli')
SCOPE = 'Experimental AI-authored English commerce routing; no production or calibrated-confidence guarantee'
ARTIFICIAL = {'request': 'Please check the progress of my parcel.', 'options': [
    {'id': 'parcel', 'text': 'Check delivery progress for a shipped order.'},
    {'id': 'cancel', 'text': 'Cancel an order before dispatch.'}]}
SPEC = {'backends': list(BACKENDS), 'candidate': nli.MODEL, 'revision': nli.REVISION,
        'template': nli.TEMPLATE, 'score': nli.SCORE, 'device': 'mps', 'dtype': 'float32',
        'calibration': 'sorted ALL supported top scores, index n-ceil(.95*n); >= accepts, margin<=1e-7 abstains',
        'development_gates': {'forced': 18, 'useful': 17, 'wrong': 1, 'none': 1},
        'confirmation_gates': {'forced': 180, 'useful': 170, 'wrong': 10, 'none': 5},
        'resource_gates': {'p95_ms': 20., 'weight_bytes': 100_000_000, 'rss_bytes': 1_000_000_000},
        'wall_budget_seconds': 3600, 'changed_option_timing': 'all supported cases, cache cleared',
        'fixtures': 'reverse/rename every scored case; changed text vs cleared cache on first development case',
        'no_training': True, 'no_rescue': True, 'confirmation_requires_eligible_calibration': True}


def code_hash():
    return digest({p: sha(Path(__file__).parent/p) for p in [
        'tiny_nli_experiment.py', 'tiny_nli_data.py', 'nli_runtime.py', 'runtime.py',
        'runtime_acceptance.py', 'models.py', 'benchmark.py', 'adequacy_data.py', 'projector_data.py']})


def assets():
    return {name: {str(p.relative_to(base)): {'sha256': sha(p), 'bytes': p.stat().st_size}
                   for p in sorted(base.rglob('*')) if p.is_file()}
            for name, base in [('minilm', previous.SNAPSHOT), ('nli', nli.SNAPSHOT)]}


def source():
    data = {part: read(path) for part, path in DATA.items()}; seen = set()
    for part, d in data.items():
        want = {'development': (40, 20), 'regression': (100, 20), 'confirmation': (300, 100)}[part]
        cases = d['cases']
        if (len(cases), sum(c['gold'] is None for c in cases)) != want or len({c['id'] for c in cases}) != len(cases):
            raise ValueError('Source case counts/IDs differ')
        for c in cases:
            oo = runtime.normalize_options(c['options']); key = canonical(c['request'])
            if not key or key in seen or (c['gold'] is not None and c['gold'] not in {o.id for o in oo}):
                raise ValueError('Duplicate/invalid source case')
            seen.add(key)
    packet = read(ROOT/'blind-cases.json'); mapping = read(ROOT/'blind-mapping.json')
    review = read(ROOT/'blind-review.json'); seal = read(ROOT/'review-sealed.json')
    if (seal['packet_sha256'] != digest(packet) or seal['mapping_sha256'] != digest(mapping)
        or seal['review_sha256'] != sha(ROOT/'blind-review.json') or seal['disagreements']
        or review['packet_sha256'] != digest(packet) or seal.get('reviewed') != 300):
        raise ValueError('Review seal differs')
    mm = {x['opaque_id']: x for x in mapping}; jj = {x['opaque_id']: x for x in review['judgments']}
    cc = {c['id']: c for c in data['confirmation']['cases']}
    if (len(packet) != 300 or len(mapping) != 300 or len(review['judgments']) != 300
        or len(mm) != 300 or len(jj) != 300 or {x['opaque_id'] for x in packet} != set(mm)
        or set(mm) != set(jj) or {m['id'] for m in mapping} != set(cc)):
        raise ValueError('Review exact coverage differs')
    for x in packet:
        m = mm[x['opaque_id']]; c = cc[m['id']]; expected = None if c['gold'] is None else m['option_ids'][c['gold']]
        if (set(x) != {'opaque_id', 'request', 'options'} or x['request'] != c['request']
            or x['options'] != [{'id': m['option_ids'][o['id']], 'text': o['text']} for o in c['options']]
            or m['expected'] != expected or jj[x['opaque_id']]['choice_id'] != expected
            or jj[x['opaque_id']]['judgment'] != ('none' if expected is None else 'select')):
            raise ValueError('Review/source correspondence differs')
    return data, {'data': {str(p): sha(p) for p in DATA.values()},
                  'review_files': {p: sha(ROOT/p) for p in ['blind-cases.json', 'blind-mapping.json', 'blind-review.json', 'review-sealed.json']}}


def token_check(data):
    from transformers import AutoTokenizer
    audits = {}
    for backend, snapshot in [('minilm', previous.SNAPSHOT), ('nli', nli.SNAPSHOT)]:
        t = AutoTokenizer.from_pretrained(snapshot, local_files_only=True); rows = {}
        for part, d in data.items():
            rows[part] = []
            for c in d['cases']:
                raw = t([c['request']]+[o['text'] for o in c['options']], truncation=False)['input_ids']
                lengths = list(map(len, raw))
                if lengths[0] > 128 or max(lengths[1:]) > 48: raise ValueError('Raw token limit exceeded')
                if backend == 'nli':
                    pairs = t([c['request']]*len(c['options']), [nli.hypothesis(o['text']) for o in c['options']], truncation=False)['input_ids']
                    if max(map(len, pairs)) > 512: raise ValueError('Pair token limit exceeded')
                    rows[part].append({'id': c['id'], 'raw_lengths': lengths, 'pair_lengths': list(map(len, pairs)),
                                       'raw_tokens_sha256': digest(raw), 'pair_tokens_sha256': digest(pairs)})
                else: rows[part].append({'id': c['id'], 'lengths': lengths, 'token_ids_sha256': digest(raw)})
        path = ROOT/('candidate-token-audit.json' if backend == 'nli' else 'baseline-token-audit.json')
        if read(path)['rows'] != rows: raise ValueError('Canonical token audit differs')
        audits[backend] = sha(path)
    return audits


def freeze():
    if FREEZE.exists(): raise FileExistsError('Freeze already exists')
    data, binding = source()
    write_new(FREEZE, {'spec': SPEC, 'source': binding, 'tokens': token_check(data), 'assets': assets(),
                      'code': code_hash(), 'brief': sha(BRIEF), 'packages': versions()})


def versions():
    return {n: importlib.metadata.version(n) for n in ['numpy', 'torch', 'transformers', 'sentence-transformers', 'scikit-learn']}


def check():
    f = read(FREEZE); data, binding = source()
    if (f['spec'] != SPEC or f['source'] != binding or f['tokens'] != token_check(data)
        or f['assets'] != assets() or f['code'] != code_hash() or f['brief'] != sha(BRIEF) or f['packages'] != versions()):
        raise ValueError('Frozen source/code/assets/tokens differ')
    return f, data


def guard(stage):
    if list(ROOT.glob('*-failed.json')) or (ROOT/f'{stage}-started.json').exists() or (ROOT/f'{stage}.json').exists():
        raise FileExistsError('Prior start/outcome/failure; no retries')


def deadline():
    records = [read(p) for p in ROOT.glob('*.json')]
    used = sum(r.get('stage_wall_seconds', 0.) for r in records if isinstance(r, dict))
    return time.perf_counter()+max(0., 3600-used)


def remaining(end):
    if time.perf_counter() >= end: raise RuntimeError('One-hour experiment wall budget exhausted')


def router(backend, threshold=-1e300):
    profile = (nli.NLIProfile if backend == 'nli' else runtime.DecisionProfile)(threshold, SCOPE)
    return (nli.NLIRouter if backend == 'nli' else runtime.Router)(profile, device='mps', local_files_only=True)


def rss():
    x = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    return int(x if sys.platform == 'darwin' else x*1024)


def smoke():
    import torch
    f, _ = check(); guard('smoke'); end = deadline(); start = time.perf_counter()
    write_new(ROOT/'smoke-started.json', {'freeze': digest(f)})
    model = router('nli'); actual = model.decide(**{'request': ARTIFICIAL['request'], 'options': ARTIFICIAL['options']})
    backend = model._backend
    tokens = backend.tokenizer([ARTIFICIAL['request']]*2, [nli.hypothesis(x['text']) for x in ARTIFICIAL['options']],
                               padding=True, truncation=False, return_tensors='pt')
    with torch.inference_mode(): raw = backend.model(**{k: v.to(backend.model.device) for k, v in tokens.items()}).logits.cpu().tolist()
    error = max(abs(actual.native_logits[o['id']][j]-raw[i][j]) for i, o in enumerate(ARTIFICIAL['options']) for j in range(2))
    if (error > 1e-5 or len(actual.scores) != 2
        or any(actual.scores[o['id']] != float(raw[i][0])-float(raw[i][1]) for i, o in enumerate(ARTIFICIAL['options']))):
        raise ValueError('Artificial adapter/native-logit smoke failed')
    remaining(end)
    write_new(ROOT/'smoke.json', {'freeze': digest(f), 'artificial_input': ARTIFICIAL, 'direct_logit_error': error,
                                 'passed': True, 'process_id': os.getpid(), 'stage_wall_seconds': time.perf_counter()-start})


def threshold(cases, rows):
    if [x['id'] for x in rows] != [c['id'] for c in cases] or any('error' in r for r in rows):
        raise ValueError('Incomplete calibration scores')
    values = sorted(r['top_score'] for c, r in zip(cases, rows, strict=True) if c['gold'] is not None)
    if not values or not np.isfinite(values).all(): raise ValueError('Invalid supported calibration scores')
    return float(values[len(values)-math.ceil(.95*len(values))])


def replay(cases, rows, backend, cutoff):
    profile = (nli.NLIProfile if backend == 'nli' else runtime.DecisionProfile)(cutoff, SCOPE)
    out = []
    for c, r in zip(cases, rows, strict=True):
        if r['id'] != c['id'] or set(r['scores']) != {o['id'] for o in c['options']}: raise ValueError('Score/source coverage differs')
        if backend == 'nli':
            if set(r['native_logits']) != set(r['scores']): raise ValueError('Native logit coverage differs')
            for key, value in r['scores'].items():
                z = r['native_logits'][key]
                if len(z) != 2 or not np.isfinite(z).all() or value != z[0]-z[1]: raise ValueError('Native score arithmetic differs')
        decision = runtime.decide_from_scores(c['options'], [r['scores'][o['id']] for o in c['options']], profile)
        if decision.forced_choice_id != r['forced_choice_id'] or decision.top_score != r['top_score'] or decision.margin != r['margin']:
            raise ValueError('Raw score arithmetic differs')
        out.append({'id': c['id'], **decision.to_dict()})
    return out


def resource_gates(record):
    return {'latency': record['warm_latency_ms']['p95'] <= 20.,
            'weights': max(record['model']['parameter_bytes'], record['model']['serialized_weight_bytes']) <= 100_000_000,
            'rss': record['peak_process_rss_bytes'] <= 1_000_000_000, 'fixtures': not record['fixture_errors']}


def quality_gates(metric, confirmation=False):
    n = SPEC['confirmation_gates'] if confirmation else SPEC['development_gates']
    return {'forced': metric['supported_forced_choice_correct'] >= n['forced'],
            'useful': metric['supported_correct_accepted'] >= n['useful'],
            'wrong': metric['supported_wrong_accepted'] <= n['wrong'], 'none': metric['none_accepted'] <= n['none'],
            'errors': metric['errors'] == 0}


def calibration_check(f, data):
    c = read(ROOT/'calibration.json')
    if c['freeze'] != digest(f): raise ValueError('Calibration freeze differs')
    for backend in BACKENDS:
        dev = read(ROOT/f'development-{backend}.json')
        if c['development_hashes'][backend] != sha(ROOT/f'development-{backend}.json') or dev['freeze'] != digest(f):
            raise ValueError('Development seal differs')
        cut = threshold(data['development']['cases'], dev['rows'])
        if cut != c['thresholds'][backend]: raise ValueError('Coverage-first threshold differs')
        rr = replay(data['development']['cases'], dev['rows'], backend, cut)
        if previous.metrics(data['development']['cases'], rr) != c['metrics'][backend]: raise ValueError('Calibrated metrics differ')
    gates = {**quality_gates(c['metrics']['nli']), **resource_gates(read(ROOT/'development-nli.json'))}
    if c['candidate_gates'] != gates or c['candidate_eligible'] != all(gates.values()): raise ValueError('Eligibility differs')
    if c['candidate_eligible']:
        for backend in BACKENDS:
            path = ROOT/f'{backend}-profile.json'
            if c['profiles'][backend] != sha(path): raise ValueError('Profile seal differs')
            profile = (nli.NLIProfile if backend == 'nli' else runtime.DecisionProfile).load(path)
            if profile.threshold != c['thresholds'][backend] or profile.scope != SCOPE: raise ValueError('Profile identity differs')
    return c


def calibrate():
    f, data = check(); guard('calibration'); write_new(ROOT/'calibration-started.json', {'freeze': digest(f)})
    cuts = {}; metrics = {}; hashes = {}
    for backend in BACKENDS:
        path = ROOT/f'development-{backend}.json'; dev = read(path)
        if dev['freeze'] != digest(f): raise ValueError('Development freeze differs')
        cuts[backend] = threshold(data['development']['cases'], dev['rows'])
        metrics[backend] = previous.metrics(data['development']['cases'], replay(data['development']['cases'], dev['rows'], backend, cuts[backend]))
        hashes[backend] = sha(path)
    gates = {**quality_gates(metrics['nli']), **resource_gates(read(ROOT/'development-nli.json'))}; profiles = {}
    if all(gates.values()):
        for backend in BACKENDS:
            profile = (nli.NLIProfile if backend == 'nli' else runtime.DecisionProfile)(cuts[backend], SCOPE)
            path = ROOT/f'{backend}-profile.json'; write_new(path, asdict(profile)); profiles[backend] = sha(path)
    write_new(ROOT/'calibration.json', {'freeze': digest(f), 'development_hashes': hashes, 'thresholds': cuts,
              'metrics': metrics, 'candidate_gates': gates, 'candidate_eligible': all(gates.values()), 'profiles': profiles,
              'stop_if_ineligible': True, 'confirmation_opened': False})


def measure(backend, part):
    import torch
    f, data = check(); stage = part+'-'+backend; guard(stage)
    smoke_record = read(ROOT/'smoke.json')
    if smoke_record['freeze'] != digest(f) or not smoke_record['passed']: raise ValueError('Artificial smoke not sealed')
    cutoff = -1e300
    if part != 'development':
        cal = calibration_check(f, data)
        if not cal['candidate_eligible']: raise ValueError('Development failed; confirmation/regression prohibited')
        cutoff = cal['thresholds'][backend]
    end = deadline(); start = time.perf_counter(); write_new(ROOT/f'{stage}-started.json', {'freeze': digest(f)})
    model = router(backend, cutoff); first = model.decide(ARTIFICIAL['request'], ARTIFICIAL['options']); model.sync()
    startup = time.perf_counter()-start; cases = data[part]['cases']; rows = []; times = []; fixtures = []
    for case in cases:
        remaining(end); model.prepare(case['options']); model.sync(); tick = time.perf_counter()
        result = model.decide(case['request'], case['options']); model.sync(); elapsed = (time.perf_counter()-tick)*1000
        rows.append({'id': case['id'], **result.to_dict(), 'warm_latency_ms': elapsed, 'option_count': len(case['options'])}); times.append(elapsed)
        with (ROOT/f'{stage}-progress.jsonl').open('a') as stream:
            stream.write(json.dumps(rows[-1], ensure_ascii=False, allow_nan=False)+'\n')
        reversed_result = model.decide(case['request'], list(reversed(case['options'])))
        renamed = [{'id': 'renamed-'+str(i), 'text': o['text']} for i, o in enumerate(case['options'])]
        mapping = {o['id']: n['id'] for o, n in zip(case['options'], renamed, strict=True)}
        renamed_result = model.decide(case['request'], renamed)
        if (reversed_result.choice_id != result.choice_id or reversed_result.forced_choice_id != result.forced_choice_id
            or renamed_result.choice_id != (None if result.choice_id is None else mapping[result.choice_id])
            or renamed_result.forced_choice_id != mapping[result.forced_choice_id]): fixtures.append(case['id']+': order/ID invariance')
    # Persist raw outcomes before auxiliary measurements can fail.
    write_new(ROOT/f'{stage}-scores.json', rows)
    changed = []
    for case in [c for c in cases if c['gold'] is not None]:
        remaining(end); model.clear_cache(); model.sync(); tick = time.perf_counter(); model.decide(case['request'], case['options']); model.sync()
        changed.append({'id': case['id'], 'option_count': len(case['options']), 'ms': (time.perf_counter()-tick)*1000})
    case = data['development']['cases'][0]; altered = [dict(o) for o in case['options']]; altered[0]['text'] += ' Support action.'
    model.clear_cache(); model.decide(case['request'], case['options']); a = model.decide(case['request'], altered)
    model.clear_cache(); b = model.decide(case['request'], altered)
    if a.choice_id != b.choice_id or a.forced_choice_id != b.forced_choice_id or max(abs(a.scores[k]-b.scores[k]) for k in a.scores) > 1e-5:
        fixtures.append('same ID changed text')
    try: model.decide('word '*129, case['options']); fixtures.append('overlength accepted')
    except ValueError: pass
    remaining(end); description = model.describe(); snapshot = nli.SNAPSHOT if backend == 'nli' else previous.SNAPSHOT
    backbone = model._backend.model if backend == 'nli' else model._backend.model[0].auto_model
    description['attention_implementation'] = getattr(backbone.config, '_attn_implementation', 'not exposed')
    description['serialized_weight_bytes'] = (snapshot/'model.safetensors').stat().st_size
    def latency(values):
        return {'n': len(values), 'median': float(np.median(values)), 'p95': float(np.quantile(values, .95)), 'max': float(max(values))}
    record = {'freeze': digest(f), 'backend': backend, 'part': part, 'process_id': os.getpid(), 'rows': rows, 'scores_sha256': sha(ROOT/f'{stage}-scores.json'),
              'model': description, 'startup_and_artificial_first_decision_seconds': startup, 'warm_latency_ms': latency(times),
              'raw_warm_timings_ms': times, 'changed_options': changed, 'changed_latency_ms': latency([v['ms'] for v in changed]),
              'timing_by_option_count': {str(n): latency([r['warm_latency_ms'] for r in rows if r['option_count'] == n]) for n in sorted({r['option_count'] for r in rows})},
              'peak_process_rss_bytes': rss(), 'mps_memory': {'current_tensor_bytes': torch.mps.current_allocated_memory(),
                  'driver_allocated_bytes': torch.mps.driver_allocated_memory(), 'note': 'Overlapping accounting views; never add to RSS; not peak GPU memory'},
              'fixture_errors': fixtures, 'stage_wall_seconds': time.perf_counter()-start,
              'no_training': True, 'human_validated': False, 'fresh_process_required': True}
    if part != 'development': record['metrics'] = previous.metrics(cases, rows)
    if part == 'confirmation': record['gates'] = {**quality_gates(record['metrics'], True), **resource_gates(record)}
    write_new(ROOT/f'{stage}.json', record)


def main():
    p = argparse.ArgumentParser(); p.add_argument('stage', choices=['freeze', 'smoke', 'development', 'calibrate', 'confirmation', 'regression', 'check'])
    p.add_argument('--backend', choices=BACKENDS); args = p.parse_args()
    if args.stage in ['development', 'confirmation', 'regression'] and args.backend is None: p.error('--backend is required')
    stage = args.stage+('-'+args.backend if args.backend else '')
    try:
        if args.stage in ['development', 'confirmation', 'regression']: measure(args.backend, args.stage)
        elif args.stage == 'check': check(); print('Frozen source/assets/tokens valid')
        else: globals()[args.stage]()
    except Exception as exc:
        if args.stage not in ['freeze', 'check'] and not isinstance(exc, FileExistsError):
            path = ROOT/f'{stage}-failed.json'
            if not path.exists(): write_new(path, {'stage': stage, 'error': type(exc).__name__, 'message': str(exc), 'no_retry': True})
        raise


if __name__ == '__main__': main()
