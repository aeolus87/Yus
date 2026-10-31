"""One frozen retrospective support-detector diagnostic; no encoder training."""
import argparse
import importlib.metadata
import json
import math
import resource
import time
from collections import defaultdict
from pathlib import Path

import numpy as np
from sklearn.covariance import LedoitWolf
from threadpoolctl import threadpool_limits

from .adequacy_audit import paired_effect
from .adequacy_data import canonical
from .adequacy_evaluate import normalized_scores
from .benchmark import digest, write_new
from .familiarity import familiarity
from .projector_data import ROOT as SOURCE, partition, read, sha
from .projector_experiment import choices

ROOT = Path('benchmarks/runs/support-geometry-v1')
FREEZE = Path('benchmarks/models/support-geometry-v1-freeze.json')
BRIEF = Path('benchmarks/SUPPORT_GEOMETRY_V1_BRIEF.md')
SPEC = {
    'arm': 'projected_hybrid', 'seeds': [87, 137, 2026],
    'candidate': 'negative predicted-class normalized shared LedoitWolf quadratic distance',
    'dtype': 'float64', 'epsilon': 1e-12,
    'estimator': {'assume_centered': True, 'store_precision': True, 'block_size': 1000},
    'norm_failure': 'stop on nonfinite or norm <= epsilon; no fallback',
    'covariance_failure': 'stop if not positive definite, condition > 1e12 or precision inverse error > 1e-6',
    'calibration_quantile': .05, 'quantile_method': 'lower', 'accept_rule': 'score >= threshold',
    'bootstrap_samples': 2000, 'bootstrap_seed': 20261101,
    'calibration_resamples': 1000, 'calibration_seed': 20261112,
    'intent_resamples': 2000, 'intent_seed': 20261113,
    'diagnostic_promising': 'useful gain > 0 in each seed AND OOD acceptance change <= 0 in each seed',
    'timing': {'sessions': 3, 'requests': 64, 'warmups': 10, 'threads': 1, 'order_seed': 20261114},
    'cpu_budget_seconds': 3600, 'no_promotion': True,
    'scope': 'Retrospective synthetic Bitext, all existing final cohorts already inspected; not confirmation',
}


def code_hash():
    names = ['support_geometry.py', 'adequacy_audit.py', 'adequacy.py', 'adequacy_data.py',
             'adequacy_evaluate.py', 'projector_data.py', 'projector_experiment.py',
             'benchmark.py', 'familiarity.py']
    return digest({name: sha(Path(__file__).parent / name) for name in names})


def bindings():
    c = choices()
    cal = read(SOURCE / 'calibration-sealed.json')
    final = read(SOURCE / 'final-complete.json')
    if cal['choices_sha256'] != digest(c) or final['calibration_sha256'] != digest(cal):
        raise ValueError('Source seals differ')
    jobs = []
    for seed in SPEC['seeds']:
        jid = SPEC['arm'] + '-' + str(seed)
        j = next(j for j in c['jobs'] if j['id'] == jid)
        cr = next(r for r in cal['records'] if r['job_id'] == jid)
        fr = read(SOURCE / 'final' / (jid + '.json'))
        if cr['job_sha256'] != digest(j) or fr['job'] != j or fr['calibration'] != cr:
            raise ValueError('Source job differs')
        if digest(fr) != next(r['result_sha256'] for r in final['results'] if r['job_id'] == jid):
            raise ValueError('Source final differs')
        paths = {name: str(SOURCE / directory / (jid + ext)) for name, directory, ext in [
            ('calibration_arrays', 'calibration', '.npz'), ('final_arrays', 'final', '.npz'),
            ('final_record', 'final', '.json')]}
        if sha(paths['calibration_arrays']) != cr['features_sha256'] or sha(paths['final_arrays']) != fr['scores_sha256']:
            raise ValueError('Source arrays differ')
        jobs.append({'job': j, 'calibration': cr, 'paths': paths,
                     'hashes': {k: sha(v) for k, v in paths.items()}})
    return {'choices_sha256': digest(c), 'calibration_sha256': digest(cal),
            'final_complete_sha256': digest(final), 'manifest_sha256': digest(read(SOURCE / 'manifest.json')),
            'rows_sha256': {n: digest(partition(n)) for n in ['fit', 'calibration', 'test_id', 'test_ood']},
            'jobs': jobs}


def freeze():
    write_new(FREEZE, {'spec': SPEC, 'code_sha256': code_hash(), 'brief_sha256': sha(BRIEF),
                       'bindings': bindings(), 'packages': {n: importlib.metadata.version(n)
                                                         for n in ['numpy', 'scikit-learn', 'threadpoolctl']}})


def check():
    f = read(FREEZE)
    if f['spec'] != SPEC or f['code_sha256'] != code_hash() or f['brief_sha256'] != sha(BRIEF) or f['bindings'] != bindings():
        raise ValueError('Diagnostic freeze differs')
    if f['packages'] != {n: importlib.metadata.version(n) for n in f['packages']}:
        raise ValueError('Frozen package versions differ')
    return f


def fit_seal(f):
    seal = read(ROOT / 'fit-sealed.json')
    expected = [b['job']['id'] for b in f['bindings']['jobs']]
    if seal['freeze_sha256'] != digest(f) or [r['job_id'] for r in seal['records']] != expected or len(set(expected)) != 3:
        raise ValueError('Fit seal coverage/order differs')
    return seal


def unit(x):
    x = np.asarray(x, dtype=np.float64)
    norms = np.linalg.norm(x, axis=1, keepdims=True)
    if not np.isfinite(x).all() or not np.isfinite(norms).all() or (norms <= SPEC['epsilon']).any():
        raise ValueError('Invalid norm; no fallback')
    return x / norms


def predict(x, head):
    return (x @ np.asarray(head['coefficients']).T + np.asarray(head['intercept'])).argmax(axis=1)


def fit_geometry(x, labels, classes):
    u = unit(x)
    if set(labels) != set(classes) or len(classes) != len(set(classes)):
        raise ValueError('Class coverage/order invalid')
    y = np.asarray([classes.index(label) for label in labels])
    means = np.stack([u[y == c].mean(axis=0) for c in range(len(classes))])
    residuals = u - means[y]
    estimator = LedoitWolf(**SPEC['estimator']).fit(residuals)
    covariance, precision = estimator.covariance_, estimator.precision_
    eigen = np.linalg.eigvalsh(covariance)
    condition = float(eigen[-1] / eigen[0]) if eigen[0] > 0 else float('inf')
    inverse_error = float(np.max(np.abs(covariance @ precision - np.eye(x.shape[1]))))
    if eigen[0] <= 0 or condition > 1e12 or inverse_error > 1e-6 or not np.isfinite(precision).all():
        raise ValueError('Unusable covariance; no fallback')
    return {'means': means, 'precision': precision}, covariance, {
        'shrinkage': float(estimator.shrinkage_), 'eigen_min': float(eigen[0]),
        'eigen_max': float(eigen[-1]), 'condition': condition, 'inverse_max_error': inverse_error,
        'max_residual_mean': float(np.abs(residuals.mean(axis=0)).max()),
        'inference_geometry_bytes': int(means.nbytes + precision.nbytes),
        'saved_numeric_geometry_bytes': int(means.nbytes + precision.nbytes + covariance.nbytes),
    }


def distance_scores(x, head, geometry):
    delta = unit(x) - geometry['means'][predict(x, head)]
    scores = -np.einsum('ij,ij->i', delta @ geometry['precision'], delta)
    if not np.isfinite(scores).all() or np.any(scores > 1e-8):
        raise ValueError('Invalid quadratic scores')
    return scores


def fit():
    start = time.process_time(); f = check(); fitrows = partition('fit'); calrows = partition('calibration')
    ROOT.mkdir(parents=True, exist_ok=False); records = []
    for bound in f['bindings']['jobs']:
        j = bound['job']; jid = j['id']; head = j['probe']
        with np.load(bound['paths']['calibration_arrays'], allow_pickle=False) as a:
            xf, xc, cosine = a['fit'].copy(), a['calibration'].copy(), a['scores'].copy()
        if xf.shape != (len(fitrows), 384) or xc.shape != (len(calrows), 384):
            raise ValueError('Feature coverage differs')
        if digest(fitrows) != bound['calibration']['fit_rows_sha256'] or digest(calrows) != bound['calibration']['cal_rows_sha256']:
            raise ValueError('Fit/cal source differs')
        if not np.allclose(normalized_scores(xc, xf), cosine, rtol=0, atol=1e-5):
            raise ValueError('Baseline calibration replay differs')
        geometry, covariance, info = fit_geometry(xf, [r['category'] for r in fitrows], head['classes'])
        candidate = distance_scores(xc, head, geometry)
        thresholds = {'cosine': float(np.quantile(cosine, .05, method='lower')),
                      'distance': float(np.quantile(candidate, .05, method='lower'))}
        if thresholds['cosine'] != bound['calibration']['threshold']:
            raise ValueError('Original threshold differs')
        gp = ROOT / (jid + '-geometry.npz'); cp = ROOT / (jid + '-calibration.npz')
        np.savez_compressed(gp, **geometry, covariance=covariance)
        np.savez_compressed(cp, cosine=cosine, distance=candidate)
        records.append({'job_id': jid, 'bound_sha256': digest(bound), 'geometry_sha256': sha(gp),
                        'calibration_scores_sha256': sha(cp), 'info': info, 'thresholds': thresholds,
                        'calibration_accepted': {k: int((s >= thresholds[k]).sum())
                                                 for k, s in [('cosine', cosine), ('distance', candidate)]}})
        print(json.dumps({'fitted': jid, 'info': info, 'thresholds': thresholds}), flush=True)
    write_new(ROOT / 'fit-sealed.json', {'freeze_sha256': digest(f), 'records': records,
                                        'cpu_seconds': time.process_time() - start, 'candidate_final_scored': False})


def evaluate():
    start = time.process_time(); f = check(); seal = fit_seal(f)
    rows = partition('test_id'); ood = partition('test_ood'); allrows = rows + ood; n = len(rows)
    vectors = {k: defaultdict(list) for k in ['cosine', 'distance']}; records = []; cached = []
    for bound, record in zip(f['bindings']['jobs'], seal['records']):
        j = bound['job']; jid = j['id']; head = j['probe']; gp = ROOT / (jid + '-geometry.npz'); cp = ROOT / (jid + '-calibration.npz')
        if record['job_id'] != jid or record['bound_sha256'] != digest(bound) or sha(gp) != record['geometry_sha256'] or sha(cp) != record['calibration_scores_sha256']:
            raise ValueError('Geometry/calibration changed')
        with np.load(gp, allow_pickle=False) as a: geometry = {k: a[k].copy() for k in ['means', 'precision']}
        with np.load(bound['paths']['final_arrays'], allow_pickle=False) as a:
            x, z, cosine = a['features'].copy(), a['logits'].copy(), a['scores'].copy()
        original = read(bound['paths']['final_record']); pred = original['predictions']
        if x.shape != (len(allrows), 384) or len(pred) != len(allrows): raise ValueError('Final coverage differs')
        logits = x @ np.asarray(head['coefficients']).T + np.asarray(head['intercept'])
        ix = predict(x, head)
        if not np.allclose(logits, z, rtol=0, atol=1e-4) or not np.array_equal(ix, z.argmax(axis=1)):
            raise ValueError('Classifier changed')
        for row, p, k in zip(allrows, pred, ix):
            if p['id'] != row['id'] or p['gold'] != row['category'] or p['text_sha256'] != digest(row['text']) or p['choice'] != head['classes'][int(k)]:
                raise ValueError('Source prediction binding differs')
        with np.load(bound['paths']['calibration_arrays'], allow_pickle=False) as a: xf = a['fit'].copy()
        if not np.allclose(normalized_scores(x, xf), cosine, rtol=0, atol=1e-5): raise ValueError('Final cosine replay differs')
        distance = distance_scores(x, head, geometry)
        correct = np.asarray([head['classes'][int(k)] == row['category'] for row, k in zip(rows, ix[:n])])
        decision = {}; statistics = {}
        for method, scores in [('cosine', cosine), ('distance', distance)]:
            accepted = scores >= record['thresholds'][method]; decision[method] = accepted
            if method == 'cosine' and accepted.tolist() != [p['accepted'] for p in pred]: raise ValueError('Baseline decisions changed')
            vals = {'accuracy': correct, 'useful': correct & accepted[:n], 'coverage': accepted[:n],
                    'accepted_wrong': (~correct) & accepted[:n], 'ood': accepted[n:]}
            for key, value in vals.items(): vectors[method][key].append(value.astype(float))
            statistics[method] = {key: {'count': int(value.sum()), 'n': len(value), 'fraction': float(value.mean())} for key, value in vals.items()}
            statistics[method]['accepted_error_rate'] = float(((~correct) & accepted[:n]).sum() / accepted[:n].sum()) if accepted[:n].any() else None
        npz = ROOT / (jid + '-final.npz'); np.savez_compressed(npz, cosine=cosine, distance=distance, choices=ix, **{k+'_accepted': v for k, v in decision.items()})
        rr = {'job_id': jid, 'fit_record_sha256': digest(record), 'scores_sha256': sha(npz), 'metrics': statistics,
              'predictions': [{'id': row['id'], 'text_sha256': digest(row['text']), 'group_sha256': digest(canonical(row['text'])),
                               'gold': row['category'], 'choice': head['classes'][int(k)],
                               **{method+'_accepted': bool(v[i]) for method, v in decision.items()}}
                              for i, (row, k) in enumerate(zip(allrows, ix))]}
        write_new(ROOT / (jid + '-result.json'), rr); records.append({'job_id': jid, 'sha256': digest(rr)})
        with np.load(cp, allow_pickle=False) as a: cs = {k: a[k].copy() for k in ['cosine', 'distance']}
        cached.append((cs, {'cosine': cosine, 'distance': distance}, correct))
        print(json.dumps({'evaluated': jid, 'metrics': statistics}), flush=True)
    vectors = {m: {k: np.asarray(v) for k, v in vv.items()} for m, vv in vectors.items()}
    effects = {k: paired_effect(ood if k == 'ood' else rows, vectors['cosine'][k], vectors['distance'][k]) for k in vectors['cosine']}
    by_intent = {}
    for label in sorted({r['category'] for r in ood}):
        mask = np.asarray([r['category'] == label for r in ood])
        by_intent[label] = {'n': int(mask.sum()), **{m: vectors[m]['ood'][:, mask].mean(axis=1).tolist() for m in vectors}}
    labels = list(by_intent); rng = np.random.default_rng(SPEC['intent_seed']); intent_values = []
    for _ in range(SPEC['intent_resamples']):
        sampled = rng.choice(labels, size=len(labels), replace=True)
        ix = np.concatenate([np.flatnonzero([r['category'] == label for r in ood]) for label in sampled])
        intent_values.append(float((vectors['distance']['ood'][:, ix] - vectors['cosine']['ood'][:, ix]).mean()))
    groups = defaultdict(list)
    for i, row in enumerate(partition('calibration')): groups[canonical(row['text'])].append(i)
    groups = list(groups.values()); rng = np.random.default_rng(SPEC['calibration_seed']); sensitivity = defaultdict(list)
    for _ in range(SPEC['calibration_resamples']):
        ix = np.concatenate([groups[i] for i in rng.integers(len(groups), size=len(groups))]); stats = {}
        for method in vectors:
            vv = []
            for cs, fs, good in cached:
                accept = fs[method] >= np.quantile(cs[method][ix], .05, method='lower')
                vv.append([float((accept[:n] & good).mean()), float(accept[n:].mean())])
            stats[method] = np.mean(vv, axis=0)
        for key, value in zip(['useful', 'ood'], stats['distance'] - stats['cosine']): sensitivity[key].append(float(value))
    flags = {r['id'] for r in read(SOURCE/'manifest.json')['near_duplicate_audit']['test_id']['flagged']}
    keep = np.asarray([r['id'] not in flags for r in rows])
    promising = all(v > 0 for v in effects['useful']['seed_differences']) and all(v <= 0 for v in effects['ood']['seed_differences'])
    result = {'freeze_sha256': digest(f), 'fit_seal_sha256': digest(seal), 'results': records,
              'metrics': {m: {k: float(v.mean()) for k, v in vv.items()} for m, vv in vectors.items()},
              'effects': effects, 'per_unknown_intent': by_intent,
              'intent_cluster_effect_95': np.quantile(intent_values, [.025, .975]).tolist(),
              'calibration_effect_percentiles': {k: np.quantile(v, [.025, .5, .975]).tolist() for k, v in sensitivity.items()},
              'calibration_sensitivity_scope': 'Threshold resampling only, geometry/models/final cases fixed; not fresh confidence interval',
              'near_duplicate_exclusion': {'excluded': int((~keep).sum()), 'remaining': int(keep.sum()),
                  'useful_effect': paired_effect([r for r, k in zip(rows, keep) if k], vectors['cosine']['useful'][:, keep], vectors['distance']['useful'][:, keep])},
              'diagnostic_promising': promising, 'no_promotion': True, 'scope': SPEC['scope'],
              'cpu_seconds': time.process_time()-start, 'fit_cpu_seconds': seal['cpu_seconds']}
    write_new(ROOT / 'summary.json', result)
    print(json.dumps({'effects': effects, 'diagnostic_promising': promising}), flush=True)


def timing():
    start = time.process_time(); f = check(); seal = fit_seal(f); records = []
    calrows = partition('calibration')
    ix = sorted(range(len(calrows)), key=lambda i: digest(calrows[i]['id']))[:SPEC['timing']['requests']]
    rng = np.random.default_rng(SPEC['timing']['order_seed'])
    for bound, record in zip(f['bindings']['jobs'], seal['records']):
        jid = bound['job']['id']; head = bound['job']['probe']; gp = ROOT/(jid+'-geometry.npz')
        if sha(gp) != record['geometry_sha256']: raise ValueError('Geometry differs')
        with np.load(gp, allow_pickle=False) as a: geometry = {k: a[k].copy() for k in ['means', 'precision']}
        with np.load(bound['paths']['calibration_arrays'], allow_pickle=False) as a:
            x, ref = a['calibration'].copy(), a['fit'].copy()
        ref = ref / np.linalg.norm(ref, axis=1, keepdims=True)
        def cosine(query):
            predict(query, head)
            return familiarity(query / np.linalg.norm(query, axis=1, keepdims=True), ref)
        scorers = {'cosine': cosine, 'distance': lambda query: distance_scores(query, head, geometry)}
        for session in range(SPEC['timing']['sessions']):
            order = rng.permutation(['cosine', 'distance']).tolist()
            for method in order:
                for i in ix[:SPEC['timing']['warmups']]: scorers[method](x[i:i+1])
                ms = []
                for i in ix:
                    tick = time.perf_counter(); scorers[method](x[i:i+1]); ms.append((time.perf_counter()-tick)*1000)
                records.append({'job_id': jid, 'session': session, 'method': method, 'order': order,
                                'request_ids': [calrows[i]['id'] for i in ix], 'milliseconds': ms,
                                'median_ms': float(np.median(ms)), 'p95_ms': float(np.quantile(ms, .95))})
    write_new(ROOT/'timing.json', {'freeze_sha256': digest(f), 'fit_seal_sha256': digest(seal), 'records': records,
                                  'mean_session_medians_ms': {m: float(np.mean([r['median_ms'] for r in records if r['method']==m])) for m in ['cosine', 'distance']},
                                  'scope': 'Shared-host geometry-only CPU microbenchmark; includes normalization/raw head argmax/scoring. Excludes encoder, tokenizer, reference loading, acceptance decision and serialization. Not handler latency or speedup proof.',
                                  'cpu_seconds': time.process_time()-start})


if __name__ == '__main__':
    parser = argparse.ArgumentParser(); parser.add_argument('stage', choices=['freeze', 'fit', 'evaluate', 'timing']); args = parser.parse_args()
    # Shared total stage budget, not a fresh hour for every process.
    prior = sum(read(ROOT/name)['cpu_seconds'] for name in ['fit-sealed.json', 'summary.json', 'timing.json'] if (ROOT/name).exists())
    remaining = math.floor(SPEC['cpu_budget_seconds'] - prior)
    if remaining <= 0: raise RuntimeError('Total diagnostic CPU budget exhausted')
    resource.setrlimit(resource.RLIMIT_CPU, (remaining, remaining))
    with threadpool_limits(limits=1):
        {'freeze': freeze, 'fit': fit, 'evaluate': evaluate, 'timing': timing}[args.stage]()
