"""One preregistered frozen-picker refusal experiment. No evaluation entry point."""
import argparse
from datetime import datetime, timezone
import importlib.metadata
import json
import math
from pathlib import Path
from types import SimpleNamespace
import warnings

from .experiment_pipeline import Run, freeze as make_freeze, check_freeze, read, sha, write
from .experiment_worker import Encoder, validate_cases
from .runtime import decide_from_scores, TIE_TOLERANCE

ROOT = Path(__file__).resolve().parents[2]
SOURCE = ROOT / 'benchmarks/runs/pipeline-v2/applicability-bce-01'
PLAN = ROOT / 'research/reliability-v1/plan.json'


def features(query, action, top, margin):
    import numpy as np
    q = np.asarray(query, dtype=np.float64)
    a = np.asarray(action, dtype=np.float64)
    if q.shape != (384,) or a.shape != (384,) or not np.isfinite(q).all() or not np.isfinite(a).all():
        raise ValueError('Expected finite 384-dimensional vectors')
    return np.concatenate([np.abs(q - a), q * a, [top, margin]])


def counts(rows, scores, cut):
    if len(rows) != len(scores) or not rows or not all(math.isfinite(float(s)) for s in scores):
        raise ValueError('Finite score for every row required')
    result = dict(supported=0, none=0, forced_correct=0, correct_accepted=0,
                  wrong_supported_accepted=0, unsupported_accepted=0, supported_abstained=0)
    for row, score in zip(rows, scores, strict=True):
        accepted = row['margin'] > TIE_TOLERANCE and score >= cut
        if row['supported']:
            result['supported'] += 1
            result['forced_correct'] += row['winner_valid']
            result['correct_accepted'] += accepted and row['winner_valid']
            result['wrong_supported_accepted'] += accepted and not row['winner_valid']
            result['supported_abstained'] += not accepted
        else:
            result['none'] += 1
            result['unsupported_accepted'] += accepted
    return {k: int(v) for k, v in result.items()}


def quality(m):
    return {'forced': m['supported'] > 0 and m['forced_correct'] / m['supported'] >= .90,
            'useful': m['supported'] > 0 and m['correct_accepted'] / m['supported'] >= .85,
            'unsupported': m['none'] > 0 and m['unsupported_accepted'] / m['none'] <= .05,
            'wrong_supported': m['supported'] > 0 and m['wrong_supported_accepted'] / m['supported'] <= .05}


def calibrate(rows, scores):
    """Enumerate whole score ties; choose lowest feasible cut, never split a tie."""
    import numpy as np
    scores = np.asarray(scores, dtype=np.float64)
    if scores.ndim != 1 or len(rows) != len(scores) or not np.isfinite(scores).all() or not len(scores):
        raise ValueError('Invalid calibration score coverage')
    cuts = [*sorted(set(map(float, scores))), float(np.nextafter(scores.max(), np.inf))]
    if not math.isfinite(cuts[-1]):
        raise ValueError('Reject-all cutoff overflow')
    frontier = []
    for cut in cuts:
        m = counts(rows, scores, cut)
        frontier.append({'cut': cut, 'metrics': m, 'gates': quality(m)})
    feasible = [v for v in frontier if all(v['gates'].values())]
    # Safety-constrained diagnostic endpoint does not become a deployment cutoff.
    safe = [v for v in frontier if v['gates']['unsupported'] and v['gates']['wrong_supported']]
    safest = max(safe, key=lambda v: (v['metrics']['correct_accepted'], -v['cut'])) if safe else None
    return {'feasible': bool(feasible), 'selected': feasible[0] if feasible else None,
            'best_safe_diagnostic': safest, 'frontier': frontier}


def fit_head(x, y):
    import numpy as np
    from sklearn.exceptions import ConvergenceWarning
    from sklearn.linear_model import LogisticRegression
    from sklearn.preprocessing import StandardScaler
    from threadpoolctl import threadpool_limits
    if len(set(map(int, y))) != 2:
        raise ValueError('Each fit needs both valid and invalid selected actions')
    scaler = StandardScaler().fit(x)
    with warnings.catch_warnings(), threadpool_limits(limits=1):
        warnings.simplefilter('error', ConvergenceWarning)
        model = LogisticRegression(C=.01, solver='lbfgs', l1_ratio=0.,
                                   tol=1e-8, max_iter=2000, fit_intercept=True).fit(scaler.transform(x), y)
    weights = model.coef_[0] / scaler.scale_
    bias = float(model.intercept_[0] - weights @ scaler.mean_)
    folded = x @ weights + bias
    error = float(np.max(np.abs(folded - model.decision_function(scaler.transform(x)))))
    if not np.isfinite(weights).all() or not math.isfinite(bias) or error > 1e-9:
        raise ValueError('Nonfinite head or folding mismatch')
    return weights, bias, {'iterations': int(model.n_iter_[0]), 'folding_max_abs_error': error}


def encode_split(split, output):
    """Only three explicit historical job paths are supported; never evaluation."""
    import numpy as np
    import torch
    filenames = {'train': 'train.job.json', 'calibration': 'calibration-baseline.job.json',
                 'development': 'development-baseline.job.json'}
    if split not in filenames:
        raise ValueError('Unsupported partition; evaluation is not exposed')
    cases = read(SOURCE / filenames[split])['cases']
    validate_cases(cases)
    enc = Encoder('mps')
    enc.model.eval()
    arrays = []; queries = []; actions = []; rows = []
    with torch.inference_mode():
        for case in cases:
            enc.prepare(case['options'])
            query = enc.vectors([case['request']], 'request')
            menu = torch.cat([enc.cache[o['text']] for o in case['options']])
            scores = (query @ menu.T).flatten().cpu().tolist()
            decision = decide_from_scores(case['options'], scores, SimpleNamespace(threshold=-2., scope='Frozen original raw picker'))
            selected = next(i for i, o in enumerate(case['options']) if o['id'] == decision.forced_choice_id)
            q = query[0].cpu().numpy(); a = menu[selected].cpu().numpy()
            arrays.append(features(q, a, decision.top_score, decision.margin))
            queries.append(q); actions.append(menu.cpu().numpy())
            rows.append({'id': case['id'], 'winner_id': decision.forced_choice_id,
                         'supported': bool(case['valid_option_ids']),
                         'winner_valid': decision.forced_choice_id in case['valid_option_ids'],
                         'top_score': decision.top_score, 'margin': decision.margin,
                         'scores': decision.scores, 'option_ids': [o['id'] for o in case['options']],
                         'option_texts': [o['text'] for o in case['options']],
                         'valid_option_ids': case['valid_option_ids']})
    replay_error = None
    if split != 'train':
        original = {r['id']: r['scores'] for r in read(SOURCE / (filenames[split].replace('.job.json', '.worker.json')))['scores']}
        if set(original) != {r['id'] for r in rows}:
            raise ValueError('Original score coverage differs')
        replay_error = max(abs(v - original[r['id']][k]) for r in rows for k, v in r['scores'].items())
        if replay_error > 1e-6:
            raise ValueError('Frozen raw picker replay differs')
    out = Path(output)
    np.savez_compressed(out / (split + '-features.npz'), x=np.stack(arrays),
                        queries=np.stack(queries), actions=np.concatenate(actions),
                        counts=np.array([len(r['option_ids']) for r in rows], dtype=np.int64))
    write(out / (split + '-rows.json'), rows)
    result = {'cases': len(rows), 'features': 770, 'labels': {'valid_winner': sum(r['winner_valid'] for r in rows),
              'invalid_winner': sum(not r['winner_valid'] for r in rows)},
              'original_replay_max_abs_error': replay_error,
              'features_sha256': sha(out / (split + '-features.npz')),
              'rows_sha256': sha(out / (split + '-rows.json')),
              'encoder_parameters': 22713216, 'serialized_encoder_bytes': enc.serialized_weights_bytes}
    del enc
    torch.mps.empty_cache()
    return result


def train_groups(rows):
    data = read(ROOT / 'benchmarks/challenges/applicability-v2-reviewed-corpus.json')
    # Source schema was already qualified; only training rows provide fit metadata.
    cases = {r['id']: r for r in data['cases'] if r['split'] == 'train'}
    if set(cases) != {r['id'] for r in rows}:
        raise ValueError('Training ID coverage differs')
    return [cases[r['id']]['provenance']['lineage_group'] for r in rows]


def binary_auc(labels, scores):
    import numpy as np
    labels = np.asarray(labels); scores = np.asarray(scores)
    positive = scores[labels == 1]; negative = scores[labels == 0]
    if not len(positive) or not len(negative):
        return None
    pairs = positive[:, None] - negative[None, :]
    return float(((pairs > 0).sum() + .5 * (pairs == 0).sum()) / pairs.size)


def fit_training(output):
    import numpy as np
    out = Path(output); rows = read(out / 'train-rows.json')
    x = np.load(out / 'train-features.npz', allow_pickle=False)['x']
    y = np.array([int(r['winner_valid']) for r in rows]); groups = np.array(train_groups(rows))
    oof = np.empty(len(rows)); folds = []
    for group in sorted(set(groups)):
        held = groups == group
        w, b, audit = fit_head(x[~held], y[~held])
        oof[held] = x[held] @ w + b
        folds.append({'held_group': group, 'fit_ids': [r['id'] for r, keep in zip(rows, ~held) if keep],
                      'held_ids': [r['id'] for r, keep in zip(rows, held) if keep],
                      'held_valid_winners': int(y[held].sum()),
                      'held_invalid_winners': int((1-y[held]).sum()),
                      'held_auc': binary_auc(y[held], oof[held]),
                      **audit})
    w, b, audit = fit_head(x, y)
    control_w, control_b, control_audit = fit_head(x[:, -2:], y)
    control_scores = x[:, -2:] @ control_w + control_b
    np.savez(out / 'score-control.npz', weights=control_w, bias=np.array(control_b))
    write(out / 'score-control-train.json', {'fit': control_audit, 'parameters': 3,
          'training_diagnostic': calibrate(rows, control_scores), 'not_a_fallback_candidate': True})
    np.savez(out / 'head.npz', weights=w, bias=np.array(b))
    loaded = np.load(out / 'head.npz', allow_pickle=False)
    if not np.array_equal(w, loaded['weights']) or b != float(loaded['bias']):
        raise ValueError('Head reload differs')
    oof_result = calibrate(rows, oof)
    write(out / 'oof-scores.json', [{'id': r['id'], 'score': float(s)} for r, s in zip(rows, oof)])
    return {'recipe': 'Fixed C=.01 L2, train-only standardization; frozen original raw winner',
            'train_groups': len(folds), 'folds': folds, 'full_fit': audit,
            'head_parameters': len(w) + 1, 'head_numeric_bytes': w.nbytes + 8,
            'serialized_head_bytes': (out / 'head.npz').stat().st_size,
            'head_sha256': sha(out / 'head.npz'), 'train_in_sample': calibrate(rows, x @ w + b),
            'out_of_group_diagnostic': oof_result,
            'oof_note': 'Descriptive training-only screen, not final calibration or independent confirmation. Different fitted fold heads share pooled logit scale only approximately.'}


def score_head(output, split):
    import numpy as np
    out = Path(output); head = np.load(out / 'head.npz', allow_pickle=False)
    x = np.load(out / (split + '-features.npz'), allow_pickle=False)['x']
    if sha(out / 'head.npz') != read(out / 'fit_refusal.json')['head_sha256']:
        raise ValueError('Sealed head changed')
    return x @ head['weights'] + float(head['bias'])


def score_control(output, split, rows):
    import numpy as np
    out = Path(output)
    head = np.load(out / 'score-control.npz', allow_pickle=False)
    x = np.load(out / (split + '-features.npz'), allow_pickle=False)['x'][:, -2:]
    result = calibrate(rows, x @ head['weights'] + float(head['bias']))
    result['not_a_fallback_candidate'] = True
    return result


def execute(output):
    run = Run(output)
    config = {'name': 'Frozen-picker reliability #1', 'dataset': 'benchmarks/challenges/applicability-v2-reviewed-corpus.json'}
    write(run.path / 'config.json', config)
    try:
        plan = read(PLAN)
        if any(sha(ROOT / p) != h for p, h in plan['input_sha256'].items()):
            raise ValueError('Preregistered input changed')
        review = read(ROOT / 'research/reliability-v1/plan-review.json')
        if review.get('status') != 'approved_for_one_bounded_experiment' or review.get('plan_sha256') != sha(PLAN) or review.get('code_sha256') != sha(Path(__file__)):
            raise ValueError('Independent review does not bind the exact plan')
        paths = [PLAN, ROOT / 'research/reliability-v1/plan-review.json', Path(__file__),
                 ROOT / 'benchmarks/challenges/applicability-v2-reviewed-corpus.json',
                 ROOT / 'research/applicability-v2/qualification.json',
                 *(SOURCE / n for n in ('train.job.json', 'calibration-baseline.job.json', 'development-baseline.job.json'))]
        freeze = make_freeze(run, paths)
        freeze['reliability_packages'] = {n: importlib.metadata.version(n) for n in ('numpy', 'scikit-learn', 'threadpoolctl')}
        write(run.path / 'freeze.json', freeze)
        def stage(name, fn):
            check_freeze(run)
            if freeze['reliability_packages'] != {n: importlib.metadata.version(n) for n in freeze['reliability_packages']}:
                raise ValueError('Reliability dependencies changed')
            value = run.stage(name, fn); check_freeze(run); return value
        training = stage('training_features', lambda: encode_split('train', run.path))
        fit = stage('fit_refusal', lambda: fit_training(run.path))
        stage('calibration_features', lambda: encode_split('calibration', run.path))
        rows = read(run.path / 'calibration-rows.json')
        calibration = stage('calibration', lambda: {
            'candidate': calibrate(rows, score_head(run.path, 'calibration')),
            'cosine_control': calibrate(rows, [r['top_score'] for r in rows]),
            'score_fusion_explanatory_control': score_control(run.path, 'calibration', rows)})
        passed = calibration['candidate']['feasible']
        development = None
        if passed:
            stage('development_features', lambda: encode_split('development', run.path))
            rows = read(run.path / 'development-rows.json')
            cut = calibration['candidate']['selected']['cut']
            m = counts(rows, score_head(run.path, 'development'), cut)
            development = stage('development', lambda: {'candidate': m, 'gates': quality(m), 'frozen_cut': cut})
            passed = all(development['gates'].values())
        reason = ('Accuracy screen passed; fresh-process speed and further review still required, no promotion.' if passed else
                  'No feasible calibration cutoff meets all reliability gates; stopped before development.' if development is None else
                  'Frozen calibration cutoff failed development reliability gates; no evaluation.')
        report = {'status': 'blocked' if passed else 'candidate_rejected',
                  'reason': reason, 'stages': run.stages, 'training': training,
                  'experiment_kind': 'frozen_picker_reliability',
                  'scope': plan['scope'], 'evaluation_scored': False,
                  'fit': {k: v for k, v in fit.items() if k not in ('train_in_sample', 'out_of_group_diagnostic')},
                  'calibration': calibration, 'development': development,
                  'checks': {'calibration_reliability_passed': calibration['candidate']['feasible'],
                             **({'development_reliability_passed': all(development['gates'].values())} if development else {}),
                             'original_encoder_unchanged': True, 'picker_unchanged': True,
                             'no_evaluation_scoring': True, 'no_protected_confirmation': True},
                  'research_evaluation_scored': False, 'protected_confirmation_opened': False,
                  'model_promoted': False, 'wall_seconds': __import__('time').perf_counter() - run.started}
        check_freeze(run)
        write(run.path / 'report.json', report)
        print(json.dumps({'status': report['status'], 'reason': reason,
                          'calibration_feasible': calibration['candidate']['feasible'],
                          'development': development}, indent=2), flush=True)
        return report
    except Exception as exc:
        if not (run.path / 'report.json').exists():
            write(run.path / 'report.json', {'status': 'failed', 'reason': str(exc), 'stages': run.stages,
                                            'research_evaluation_scored': False, 'protected_confirmation_opened': False})
        raise


if __name__ == '__main__':
    parser = argparse.ArgumentParser(); parser.add_argument('--output', required=True)
    execute(parser.parse_args().output)
