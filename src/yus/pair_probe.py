"""Class-disjoint, reference-supported root-equality probe; fitting cache only."""
import argparse
import importlib.metadata
import math
import resource
import time
import warnings
from pathlib import Path

import numpy as np
from sklearn.exceptions import ConvergenceWarning
from sklearn.linear_model import LogisticRegression
from threadpoolctl import threadpool_limits

from .adequacy_data import canonical
from .benchmark import digest, write_new
from .projector_data import read, sha

ROOT = Path('benchmarks/runs/pair-probe-v1')
SOURCE = Path('benchmarks/runs/layer-support-v1')
FREEZE = Path('benchmarks/models/pair-probe-v1-freeze.json')
BRIEF = Path('benchmarks/PAIR_PROBE_V1_BRIEF.md')
PRE_REVIEW = Path('benchmarks/models/pair-probe-v1-pre-review-freeze.json')
EFFECT_COLUMNS = ['auc_gain_vs_cosine', 'negative_acceptance_reduction_vs_cosine',
                  'auc_gain_vs_control', 'negative_acceptance_reduction_vs_control']
SPEC = {
    'source': 'original MiniLM block6 cached fitting partition only',
    'label_salt': 'yus-pair-probe-v1|labels|',
    'row_salt': 'yus-pair-probe-v1|rows|',
    'positive_salt': 'yus-pair-probe-v1|positive|',
    'folds': 3, 'held_labels': 6,
    'train_reference_fraction': .5,
    'held_reference_fraction': .4, 'held_calibration_fraction': .3,
    'negative': 'highest cosine other-root reference in same split; first original fitting index breaks ties',
    'positive': 'lowest salted anchor-id/reference-id hash among same-root references',
    'pairs': 'one positive and one hard negative per anchor, positive first',
    'features': '[abs(u-v),u*v], float64 unit-normalized cached float32 vectors',
    'control': 'one affine-cosine logistic control/fold, same C/solver/pairs; two parameters; checks similarity reversal',
    'head': {'C': 1., 'solver': 'lbfgs', 'tol': 1e-4, 'max_iter': 5000,
             'fit_intercept': True, 'class_weight': None, 'scaling': 'none'},
    'calibration': 'held-label positive calibration pairs only, lower .05 quantile, accept >=',
    'score': 'linear decision_function (not rounded sigmoid)',
    'primary': 'macro mean of per-anchor-root pair AUROCs and negative acceptance fractions',
    'advance': {'mean_auc_gain': .05, 'mean_negative_acceptance_reduction': .05,
                'comparators': ['cosine', 'control'],
                'every_fold': 'strictly positive macro AUC gain AND negative acceptance reduction versus BOTH comparators'},
    'anchor_resamples': 2000, 'anchor_seed': 20261123,
    'label_resamples': 2000, 'label_seed': 20261124,
    'calibration_resamples': 1000, 'calibration_seed': 20261125,
    'uncertainty': 'fixed trained heads and fixed references/pair construction; shared references are not resampled',
    'cpu_budget_seconds': 3600, 'no_encoder_forward': True, 'no_ood_access': True,
    'no_original_calibration_or_development_access': True, 'no_final_access': True,
    'no_promotion': True, 'nonconvergence': 'stop; no scientific failure claim or fallback',
}


def key(value, salt):
    import hashlib
    return hashlib.sha256((salt + value).encode()).hexdigest()


def source():
    # Metadata is read to bind the old seal; only fit rows/features are opened.
    meta = read(SOURCE/'original/features.json')
    seal = read('benchmarks/models/layer-support-v1-features-freeze.json')
    if meta != read('benchmarks/results/layer-support-v1/original-features.json'):
        raise ValueError('Feature metadata differs')
    if next(r for r in seal['records'] if r['job_id'] == 'original')['features_record_sha256'] != digest(meta):
        raise ValueError('Original feature seal differs')
    rr = read(SOURCE/'data/fit.json')
    path = SOURCE/'original/fit.npz'
    if digest(rr) != meta['parts']['fit']['rows_sha256'] or sha(path) != meta['parts']['fit']['features_sha256']:
        raise ValueError('Fitting source differs')
    if len(rr) != 1539 or len({r['category'] for r in rr}) != 18:
        raise ValueError('Fitting cohort differs')
    if len({canonical(r['text']) for r in rr}) != len(rr) or len({r['id'] for r in rr}) != len(rr):
        raise ValueError('Repeated canonical endpoints')
    with np.load(path, allow_pickle=False) as z:
        raw = z['6'].copy()
    if raw.shape != (len(rr), 384) or raw.dtype != np.float32:
        raise ValueError('Feature schema differs')
    u = normalize(raw)
    binding = {'rows_sha256': digest(rr), 'features_sha256': sha(path),
               'metadata_sha256': digest(meta), 'parent_seal_sha256': digest(seal)}
    return rr, u, binding


def normalize(x):
    x = np.asarray(x, dtype=np.float64)
    n = np.linalg.norm(x, axis=1, keepdims=True)
    if not np.isfinite(x).all() or not np.isfinite(n).all() or (n <= 0).any():
        raise ValueError('Invalid feature norm')
    return x/n


def pair_features(u, pairs):
    a = u[[p['anchor'] for p in pairs]]
    b = u[[p['reference'] for p in pairs]]
    return np.concatenate([np.abs(a-b), a*b], axis=1)


def make_pairs(rr, u, anchors, references):
    references = sorted(references)  # Original fitting-row tie rule.
    if set(anchors) & set(references):
        raise ValueError('Anchor/reference endpoints overlap')
    result = []
    for i in sorted(anchors):
        same = [j for j in references if rr[j]['category'] == rr[i]['category']]
        other = [j for j in references if rr[j]['category'] != rr[i]['category']]
        if not same or not other:
            raise ValueError('Pair coverage missing')
        positive = min(same, key=lambda j: key(rr[i]['id']+'|'+rr[j]['id'], SPEC['positive_salt']))
        negative = other[int(np.argmax(u[other] @ u[i]))]
        result.extend({'anchor': i, 'reference': j, 'target': target,
                       'anchor_root': rr[i]['category']} for j, target in [(positive, 1), (negative, 0)])
    return result


def plan(rr, u):
    labels = sorted({r['category'] for r in rr}, key=lambda c: key(c, SPEC['label_salt']))
    if len(labels) != 18:
        raise ValueError('Require exactly eighteen labels')
    result = []
    for f in range(3):
        held = labels[6*f:6*(f+1)]
        endpoints = {name: [] for name in ['train_reference', 'train_anchor', 'held_reference', 'calibration_anchor', 'test_anchor']}
        for c in labels:
            ix = sorted([i for i, r in enumerate(rr) if r['category'] == c],
                        key=lambda i: key(canonical(rr[i]['text']), SPEC['row_salt']))
            if c in held:
                nr, nc = math.floor(.4*len(ix)), math.floor(.3*len(ix))
                endpoints['held_reference'] += ix[:nr]
                endpoints['calibration_anchor'] += ix[nr:nr+nc]
                endpoints['test_anchor'] += ix[nr+nc:]
            else:
                nr = math.floor(.5*len(ix))
                endpoints['train_reference'] += ix[:nr]
                endpoints['train_anchor'] += ix[nr:]
        sets = list(map(set, endpoints.values()))
        if set.union(*sets) != set(range(len(rr))) or sum(map(len, sets)) != len(rr):
            raise ValueError('Endpoint split overlap/incompleteness')
        for name, ix in endpoints.items():
            expected = set(held) if name.startswith('held') or name.startswith('calibration') or name.startswith('test') else set(labels)-set(held)
            if {rr[i]['category'] for i in ix} != expected:
                raise ValueError('Endpoint label coverage differs')
        pairs = {'train': make_pairs(rr, u, endpoints['train_anchor'], endpoints['train_reference']),
                 'calibration': make_pairs(rr, u, endpoints['calibration_anchor'], endpoints['held_reference']),
                 'test': make_pairs(rr, u, endpoints['test_anchor'], endpoints['held_reference'])}
        result.append({'fold': f, 'held_labels': held, 'endpoints': endpoints, 'pairs': pairs})
    return result


def code_hash():
    return digest({n: sha(Path(__file__).parent/n) for n in
                   ['pair_probe.py', 'benchmark.py', 'projector_data.py', 'adequacy_data.py']})


def pre_review_check(pp):
    old = read(PRE_REVIEW)
    archive = ROOT.with_name('pair-probe-v1-pre-review')
    if {p.name for p in archive.iterdir()} != {'plan.json', 'pre-review-code.py', 'pre-review-brief.md'}:
        raise ValueError('Pre-review archive has unexpected artifacts')
    old_code = {n: sha(archive/'pre-review-code.py') if n == 'pair_probe.py' else sha(Path(__file__).parent/n)
                for n in ['pair_probe.py', 'benchmark.py', 'projector_data.py', 'adequacy_data.py']}
    if old['code_sha256'] != digest(old_code) or old['brief_sha256'] != sha(archive/'pre-review-brief.md'):
        raise ValueError('Pre-review snapshots differ')
    if old['plan_sha256'] != digest(pp) or pp != read(archive/'plan.json'):
        raise ValueError('Reviewed pair plan must equal original prepare-only plan')
    return sha(PRE_REVIEW)


def freeze():
    start = time.process_time()
    if ROOT.exists() or FREEZE.exists():
        raise FileExistsError('Probe already prepared')
    rr, u, binding = source()
    pp = plan(rr, u)
    pre_review = pre_review_check(pp)
    ROOT.mkdir(parents=True)
    write_new(ROOT/'plan.json', pp)
    write_new(FREEZE, {'spec': SPEC, 'source': binding, 'plan_sha256': digest(pp),
                      'code_sha256': code_hash(), 'brief_sha256': sha(BRIEF),
                      'pre_review_seal_sha256': pre_review,
                      'packages': {n: importlib.metadata.version(n) for n in ['numpy', 'scikit-learn']},
                      'cpu_seconds': time.process_time()-start})


def check():
    f = read(FREEZE)
    rr, u, binding = source()
    pp = read(ROOT/'plan.json')
    if f['spec'] != SPEC or f['source'] != binding or f['code_sha256'] != code_hash() or f['brief_sha256'] != sha(BRIEF) or f['pre_review_seal_sha256'] != sha(PRE_REVIEW):
        raise ValueError('Probe freeze changed')
    if digest(pp) != f['plan_sha256'] or pp != plan(rr, u):
        raise ValueError('Pair plan differs')
    if f['pre_review_seal_sha256'] != pre_review_check(pp):
        raise ValueError('Pre-review archive changed')
    if f['packages'] != {n: importlib.metadata.version(n) for n in f['packages']}:
        raise ValueError('Packages differ')
    return f, rr, u, pp


def scores(u, pairs, head):
    x = pair_features(u, pairs)
    learned = x @ np.asarray(head['coefficients']) + head['intercept']
    cosine = np.asarray([u[p['anchor']] @ u[p['reference']] for p in pairs])
    if not np.isfinite(learned).all() or not np.isfinite(cosine).all():
        raise ValueError('Invalid pair score')
    control = cosine*head['control']['coefficient']+head['control']['intercept']
    if not np.isfinite(control).all():
        raise ValueError('Invalid control score')
    return {'linear': learned, 'cosine': cosine, 'control': control}


def validate_heads(heads, f, pp):
    if heads['freeze_sha256'] != digest(f) or [h['fold'] for h in heads['heads']] != [0, 1, 2]:
        raise ValueError('Head freeze/fold coverage differs')
    for h, fold in zip(heads['heads'], pp, strict=True):
        coef = np.asarray(h['coefficients'])
        scalar = np.asarray([h['intercept'], h['control']['coefficient'], h['control']['intercept']])
        if coef.shape != (768,) or not np.isfinite(coef).all() or scalar.shape != (3,) or not np.isfinite(scalar).all():
            raise ValueError('Head shape/finite values differ')
        if h['classes'] != [0, 1] or h['train_pairs'] != len(fold['pairs']['train']):
            raise ValueError('Head class/pair schema differs')
        if not 0 < h['n_iter'] < 5000 or not 0 < h['control']['n_iter'] < 5000:
            raise ValueError('Convergence record differs')


def train():
    start = time.process_time()
    f, _, u, pp = check()
    if {p.name for p in ROOT.iterdir()} != {'plan.json'}:
        raise FileExistsError('Unexpected training/downstream artifacts; refuse refit')
    heads = []
    for fold in pp:
        pairs = fold['pairs']['train']
        x = pair_features(u, pairs)
        y = np.asarray([p['target'] for p in pairs])
        with warnings.catch_warnings():
            warnings.simplefilter('error', ConvergenceWarning)
            model = LogisticRegression(C=1., solver='lbfgs', tol=1e-4, max_iter=5000,
                                       fit_intercept=True, class_weight=None).fit(x, y)
        if model.n_iter_[0] >= 5000 or model.classes_.tolist() != [0, 1]:
            raise ValueError('Nonconvergence/class schema; no fallback')
        head = {'fold': fold['fold'], 'coefficients': model.coef_[0].tolist(),
                'intercept': float(model.intercept_[0]), 'n_iter': int(model.n_iter_[0]),
                'classes': model.classes_.tolist(), 'train_pairs': len(y)}
        if not np.allclose(model.decision_function(x), x @ np.asarray(head['coefficients'])+head['intercept'], rtol=0, atol=1e-12):
            raise ValueError('Export replay differs')
        cosine = np.asarray([u[p['anchor']] @ u[p['reference']] for p in pairs])
        with warnings.catch_warnings():
            warnings.simplefilter('error', ConvergenceWarning)
            control = LogisticRegression(C=1., solver='lbfgs', tol=1e-4, max_iter=5000,
                                         fit_intercept=True, class_weight=None).fit(cosine[:, None], y)
        if control.n_iter_[0] >= 5000 or control.classes_.tolist() != [0, 1]:
            raise ValueError('Control nonconvergence/class schema; no fallback')
        head['control'] = {'coefficient': float(control.coef_[0, 0]), 'intercept': float(control.intercept_[0]),
                           'n_iter': int(control.n_iter_[0])}
        if not np.allclose(control.decision_function(cosine[:, None]), scores(u, pairs, head)['control'], rtol=0, atol=1e-12):
            raise ValueError('Control export replay differs')
        heads.append(head)
    record = {'freeze_sha256': digest(f), 'heads': heads, 'cpu_seconds': time.process_time()-start}
    validate_heads(record, f, pp)
    write_new(ROOT/'heads.json', record)


def calibrate():
    start = time.process_time()
    f, _, u, pp = check()
    heads = read(ROOT/'heads.json')
    validate_heads(heads, f, pp)
    if (ROOT/'calibration-sealed.json').exists() or (ROOT/'summary.json').exists():
        raise FileExistsError('Calibration/outcomes already exist')
    records = []
    for fold, head in zip(pp, heads['heads'], strict=True):
        pairs = fold['pairs']['calibration']
        sc = scores(u, pairs, head)
        positive = np.asarray([p['target'] == 1 for p in pairs])
        records.append({'fold': fold['fold'], 'positive_n': int(positive.sum()),
                        'thresholds': {k: float(np.quantile(v[positive], .05, method='lower')) for k, v in sc.items()},
                        'positive_accepted': {k: int((v[positive] >= np.quantile(v[positive], .05, method='lower')).sum()) for k, v in sc.items()}})
    write_new(ROOT/'calibration-sealed.json', {'freeze_sha256': digest(f), 'heads_sha256': digest(heads),
              'records': records, 'test_scores_opened': False, 'cpu_seconds': time.process_time()-start})


def auc(positive, negative):
    delta = positive[:, None] - negative[None, :]
    return float(((delta > 0) + .5*(delta == 0)).mean())


def per_label(pairs, sc, thresholds):
    result = []
    for c in sorted({p['anchor_root'] for p in pairs}):
        ix = [i for i, p in enumerate(pairs) if p['anchor_root'] == c]
        if len(ix) % 2 or any(pairs[i]['target'] != (1 if j % 2 == 0 else 0) for j, i in enumerate(ix)):
            raise ValueError('Pair ordering differs')
        record = {'label': c, 'anchors': len(ix)//2}
        for name, v in sc.items():
            pos, neg = v[ix[::2]], v[ix[1::2]]
            record[name] = {'auc': auc(pos, neg),
                            'negative_acceptance': float((neg >= thresholds[name]).mean()),
                            'positive_acceptance': float((pos >= thresholds[name]).mean()),
                            'balanced_accuracy_zero': float(((pos >= 0).mean()+(neg < 0).mean())/2) if name == 'linear' else None}
        result.append(record)
    return result


def macro(records, name):
    return {k: float(np.mean([r[name][k] for r in records])) for k in ['auc', 'negative_acceptance', 'positive_acceptance']}


def evaluate():
    start = time.process_time()
    f, _, u, pp = check()
    heads = read(ROOT/'heads.json'); seal = read(ROOT/'calibration-sealed.json')
    validate_heads(heads, f, pp)
    if seal['freeze_sha256'] != digest(f) or seal['heads_sha256'] != digest(heads):
        raise ValueError('Calibration/head bindings differ')
    if [r['fold'] for r in seal['records']] != [0, 1, 2] or seal['test_scores_opened']:
        raise ValueError('Calibration fold/sealing schema differs')
    if (ROOT/'summary.json').exists() or (ROOT/'test-scores.npz').exists():
        raise FileExistsError('Test outcomes already exist')
    result = []; arrays = {}; anchor_effects = []; label_effects = []; sensitivity = []
    rng = np.random.default_rng(SPEC['anchor_seed'])
    calrng = np.random.default_rng(SPEC['calibration_seed'])
    for fold, head, cal in zip(pp, heads['heads'], seal['records'], strict=True):
        fi = fold['fold']; pairs = fold['pairs']['test']
        cc = scores(u, fold['pairs']['calibration'], head)
        thresholds = {k: float(np.quantile(v[::2], .05, method='lower')) for k, v in cc.items()}
        if thresholds != cal['thresholds'] or fi != head['fold'] or fi != cal['fold']:
            raise ValueError('Calibration replay differs')
        if cal['positive_n'] != len(cc['linear'][::2]) or cal['positive_accepted'] != {k: int((v[::2] >= thresholds[k]).sum()) for k, v in cc.items()}:
            raise ValueError('Calibration counts differ')
        sc = scores(u, pairs, head)
        records = per_label(pairs, sc, thresholds)
        mm = {k: macro(records, k) for k in sc}
        effect = {}
        for base in ['cosine', 'control']:
            effect['auc_gain_vs_'+base] = mm['linear']['auc']-mm[base]['auc']
            effect['negative_acceptance_reduction_vs_'+base] = mm[base]['negative_acceptance']-mm['linear']['negative_acceptance']
        result.append({'fold': fi, 'test_anchors': len(pairs)//2, 'per_label': records, 'macro': mm, 'effect': effect,
                       'favorable': all(v > 0 for v in effect.values())})
        for k, v in sc.items(): arrays[f'fold{fi}_{k}'] = v
        for c in sorted(fold['held_labels']):
            ix = [i for i, p in enumerate(pairs) if p['anchor_root'] == c]
            n = len(ix)//2; draw = rng.integers(n, size=(SPEC['anchor_resamples'], n))
            stats = {}
            for k, v in sc.items():
                pos, neg = v[ix[::2]], v[ix[1::2]]
                delta = pos[:, None]-neg[None, :]; matrix = (delta > 0)+.5*(delta == 0)
                aa = np.asarray([matrix[np.ix_(d, d)].mean() for d in draw])
                nn = (neg >= thresholds[k])[draw].mean(axis=1)
                stats[k] = np.column_stack([aa, nn])
            anchor_effects.append(np.column_stack([v for base in ['cosine', 'control'] for v in
                [stats['linear'][:, 0]-stats[base][:, 0], stats[base][:, 1]-stats['linear'][:, 1]]]))
        label_effects.extend([[v for base in ['cosine', 'control'] for v in
            [r['linear']['auc']-r[base]['auc'], r[base]['negative_acceptance']-r['linear']['negative_acceptance']]] for r in records])
        cd = calrng.integers(len(cc['linear'][::2]), size=(SPEC['calibration_resamples'], len(cc['linear'][::2])))
        fold_sensitivity = []
        for d in cd:
            th = {k: float(np.quantile(v[::2][d], .05, method='lower')) for k, v in cc.items()}
            rs = per_label(pairs, sc, th); met = {k: macro(rs, k) for k in sc}
            fold_sensitivity.append([v for base in ['cosine', 'control'] for v in
                [met[base]['negative_acceptance']-met['linear']['negative_acceptance'],
                 met['linear']['positive_acceptance']-met[base]['positive_acceptance']]])
        sensitivity.append(fold_sensitivity)
    ae = np.mean(anchor_effects, axis=0); le = np.asarray(label_effects)
    lrng = np.random.default_rng(SPEC['label_seed']); ld = lrng.integers(18, size=(SPEC['label_resamples'], 18))
    effects = dict(zip(EFFECT_COLUMNS, map(float, le.mean(axis=0))))
    criteria = {c: value >= .05 for c, value in effects.items()}
    criteria['every_fold_favorable'] = all(r['favorable'] for r in result)
    np.savez_compressed(ROOT/'test-scores.npz', **arrays)
    summary = {'freeze_sha256': digest(f), 'calibration_seal_sha256': digest(seal),
               'heads_sha256': digest(heads), 'test_scores_sha256': sha(ROOT/'test-scores.npz'),
               'folds': result, 'mean_effects': effects, 'criteria': criteria,
               'advance_screen_pass': all(criteria.values()),
               'uncertainty': {'columns': list(effects), 'anchor_cluster_95': np.quantile(ae, [.025, .975], axis=0).tolist(),
                               'label_mixture_sensitivity_95': np.quantile(le[ld].mean(axis=1), [.025, .975], axis=0).tolist(),
                               'scope': SPEC['uncertainty']+'; overlapping fold training sets, not independent training seeds or confirmation'},
               'calibration_sensitivity': {'columns': [v for base in ['cosine', 'control'] for v in
                               ['negative_acceptance_reduction_vs_'+base, 'positive_acceptance_difference_vs_'+base]],
                   'percentiles_2_5_50_97_5': np.quantile(np.mean(sensitivity, axis=0), [.025, .5, .975], axis=0).tolist(),
                   'scope': 'paired positive-calibration-anchor resampling within folds, fixed references/heads/test scores'},
               'parameter_count_each_head': 769, 'control_parameter_count': 2, 'float64_numeric_head_bytes': 769*8,
               'not_ood_detection': True, 'no_promotion': True, 'no_final_access': True,
               'cpu_seconds': time.process_time()-start}
    write_new(ROOT/'summary.json', summary)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(); parser.add_argument('stage', choices=['freeze', 'train', 'calibrate', 'evaluate'])
    args = parser.parse_args()
    spent = sum(read(p)['cpu_seconds'] for p in [FREEZE, ROOT/'heads.json', ROOT/'calibration-sealed.json', ROOT/'summary.json'] if p.exists())
    remaining = math.floor(SPEC['cpu_budget_seconds']-spent)
    if remaining <= 0: raise RuntimeError('CPU budget exhausted')
    resource.setrlimit(resource.RLIMIT_CPU, (remaining, remaining))
    with threadpool_limits(limits=1):
        {'freeze': freeze, 'train': train, 'calibrate': calibrate, 'evaluate': evaluate}[args.stage]()
