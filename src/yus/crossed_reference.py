"""Retrospective fixed-weight query/reference crossing, with no bank selection."""
import argparse
import gc
import importlib.metadata
from pathlib import Path

import numpy as np

from . import operation_repair_v2 as repair
from . import teacher_qualification as tq
from .benchmark import digest, write_new
from .projector_data import read, sha

ROOT = Path('benchmarks/runs/crossed-reference-v1')
FREEZE = Path('benchmarks/models/crossed-reference-v1-freeze.json')
BRIEF = Path('benchmarks/CROSSED_REFERENCE_V1_BRIEF.md')
OLD = Path('benchmarks/challenges/operation-topic-v1.json')
NEW = repair.EVAL
ANCILLARY = [Path('research/YUS_CROSSED_REFERENCE_V1_PROPOSAL.md'),
             Path('research/YUS_CROSSED_REFERENCE_V1_CHALLENGE.md')]
SPEC = {'models': ['parent', 'replay', 'repair'], 'query_sets': ['old', 'new'],
        'reference_banks': ['old', 'new'], 'queries_per_set': 36, 'references_per_bank': 6,
        'pairs_per_cell': 216, 'pairs_total': 2592, 'directional_inputs': 5184,
        'new_cross_pairs': 1296, 'diagonal_control_pairs': 1296,
        'score': 'raw pair, both directional logits averaged, mean2fixedreferences/class, firstclass tie',
        'cutoff': -3.635312557220459, 'cutoff_scope': 'individual pair only, never class means',
        'batch': 32, 'forward_budget_seconds_per_model_cell': 120,
        'diagonal_replay_tolerance': 1e-4,
        'analysis': 'all cells; paired bank changes within identical queries; no paired query-set causal estimate',
        'no_training': True, 'no_bank_selection': True, 'no_recalibration': True,
        'no_promotion': True, 'no_protected_access': True,
        'scope': 'retrospective inspected authored diagnostic; no new confirmation or natural-user accuracy'}


def code_hash():
    return digest({n: sha(Path(__file__).parent/n) for n in
                   ['crossed_reference.py', 'operation_repair_v2.py', 'pair_batch.py',
                    'teacher_qualification.py', 'pair_probe.py', 'benchmark.py',
                    'projector_data.py', 'adequacy_data.py']})


def source():
    pf, _, new, _ = repair.check(); old = read(OLD)
    if sha(OLD) != read('benchmarks/models/operation-topic-v1-freeze.json')['data_sha256']:
        raise ValueError('Original authored data changed')
    if old['contract'] != new['contract'] or old['class_order'] != new['class_order']:
        raise ValueError('Target contracts differ')
    summary = read(repair.ROOT/'summary.json'); training = read(repair.ROOT/'training.json')
    training_seal = read('benchmarks/models/operation-repair-v2-training-seal.json')
    if (summary != read('benchmarks/results/operation-repair-v2-summary.json')
        or summary['scores_sha256'] != sha(repair.ROOT/'scores.npz')
        or summary['freeze'] != digest(pf) or summary['training'] != digest(training)
        or training_seal['training'] != training or training_seal['freeze_sha256'] != digest(pf)):
        raise ValueError('Parent outcome binding differs')
    paths = {'parent': tq.ROOT/'fold1-weights.safetensors',
             **{a: repair.ROOT/f'{a}-weights.safetensors' for a in ['replay', 'repair']}}
    expected = {'parent': pf['binding']['parent_weights'], **{x['arm']: x['weights_sha256'] for x in training['records']}}
    if {a: sha(p) for a, p in paths.items()} != expected: raise ValueError('Frozen model weights differ')
    datasets = {'old': old, 'new': new}; cells = {}; plan = {}
    for q in ['old', 'new']:
        for b in ['old', 'new']:
            name = q+'_'+b
            cells[name] = {'class_order': old['class_order'], 'queries': datasets[q]['queries'],
                           'references': datasets[b]['references']}
            plan[name] = repair.authored_pairs(cells[name])
            if len(plan[name]) != 216: raise ValueError('Cell coverage differs')
    return cells, plan, paths, {'repair_freeze': digest(pf), 'repair_summary': digest(summary),
               'repair_training': digest(training), 'parent_arrays': sha(repair.ROOT/'scores.npz'),
               'repair_training_seal': digest(training_seal),
               'data': {str(p): sha(p) for p in [OLD, NEW]}, 'weights': expected}


def freeze():
    if ROOT.exists() or FREEZE.exists(): raise FileExistsError('Already prepared')
    cells, plan, _, binding = source(); ROOT.mkdir(parents=True)
    arrays = {}; lengths = {}
    for name, pairs in plan.items():
        tokens, lengths[name] = repair.tokenize(pairs)
        arrays.update({name+'_'+k: v for k, v in tokens.items()})
    np.savez_compressed(ROOT/'tokens.npz', **arrays)
    write_new(ROOT/'plan.json', plan)
    write_new(FREEZE, {'spec': SPEC, 'source': binding, 'plan': digest(plan),
                      'tokens': sha(ROOT/'tokens.npz'), 'lengths': lengths, 'code': code_hash(),
                      'brief': sha(BRIEF), 'ancillary': {str(p): sha(p) for p in ANCILLARY},
                      'packages': {n: importlib.metadata.version(n) for n in ['numpy', 'torch', 'transformers']}})


def check():
    f = read(FREEZE); cells, plan, paths, binding = source()
    if f['spec'] != SPEC or f['source'] != binding or f['code'] != code_hash() or f['brief'] != sha(BRIEF):
        raise ValueError('Freeze/source/code differs')
    if f['ancillary'] != {str(p): sha(p) for p in ANCILLARY} or f['packages'] != {n: importlib.metadata.version(n) for n in f['packages']}:
        raise ValueError('Prescore notes/packages differ')
    if f['plan'] != digest(plan) or read(ROOT/'plan.json') != plan or f['tokens'] != sha(ROOT/'tokens.npz'):
        raise ValueError('Plan/token binding differs')
    keys = set()
    with np.load(ROOT/'tokens.npz', allow_pickle=False) as ar:
        for cell, pairs in plan.items():
            expected, length = repair.tokenize(pairs)
            if f['lengths'][cell] != length: raise ValueError('Token length differs')
            for k, v in expected.items():
                key = cell+'_'+k; keys.add(key)
                if ar[key].dtype != np.int64 or not np.array_equal(v, ar[key]): raise ValueError('Canonical token replay differs')
        if set(ar.files) != keys: raise ValueError('Token keys differ')
    return f, cells, plan, paths


def bank_comparison(old, new):
    a, b = old['rows'], new['rows']
    if [x['id'] for x in a] != [x['id'] for x in b] or [x['target'] for x in a] != [x['target'] for x in b]:
        raise ValueError('Bank comparison requires identical queries/targets')
    rows = []; transitions = {'both_correct': 0, 'both_wrong': 0, 'wrong_to_correct': 0, 'correct_to_wrong': 0}
    for x, y in zip(a, b, strict=True):
        ok1, ok2 = x['predicted'] == x['target'], y['predicted'] == y['target']
        kind = ('both_correct' if ok1 else 'wrong_to_correct') if ok2 else ('correct_to_wrong' if ok1 else 'both_wrong')
        transitions[kind] += 1
        rows.append({'id': x['id'], 'target': x['target'], 'old_bank_predicted': x['predicted'],
                     'new_bank_predicted': y['predicted'], 'transition': kind,
                     'prediction_changed': x['predicted'] != y['predicted'],
                     'target_margin_delta_new_minus_old': y['target_margin']-x['target_margin']})
    by_class = {c: {'transitions': {kind: sum(x['target'] == c and x['transition'] == kind for x in rows) for kind in transitions},
                    'prediction_changes': sum(x['target'] == c and x['prediction_changed'] for x in rows),
                    'mean_target_margin_delta': float(np.mean([x['target_margin_delta_new_minus_old'] for x in rows if x['target'] == c]))}
                for c in repair.CLASSES if any(x['target'] == c for x in rows)}
    return {'correct_delta_new_minus_old': new['correct']-old['correct'], 'transitions': transitions, 'by_class': by_class,
            'prediction_changes': sum(x['prediction_changed'] for x in rows),
            'mean_target_margin_delta': float(np.mean([x['target_margin_delta_new_minus_old'] for x in rows])),
            'median_target_margin_delta': float(np.median([x['target_margin_delta_new_minus_old'] for x in rows])),
            'rows': rows}


def summarize(cells, arrays):
    records = {}
    for arm in SPEC['models']:
        scores = {}
        for cell, d in cells.items():
            mean = arrays[arm+'_'+cell]; orders = arrays[arm+'_'+cell+'_orders']; n = 216
            if (mean.shape != (n,) or orders.shape != (2*n,) or not np.isfinite(orders).all()
                or not np.array_equal(mean, (orders[:n]+orders[n:])/2)):
                raise ValueError('Score shape/averaging differs')
            scores[cell] = repair.classify(d, mean)
        records[arm] = {'cells': scores, 'paired_bank_effect': {
            q: bank_comparison(scores[q+'_old'], scores[q+'_new']) for q in ['old', 'new']}}
    # All cell contrasts retained; no best bank or aggregate winner selected.
    contrasts = {cell: {a+'_minus_parent': records[a]['cells'][cell]['correct']-records['parent']['cells'][cell]['correct']
                        for a in ['replay', 'repair']} |
                       {'repair_minus_replay': records['repair']['cells'][cell]['correct']-records['replay']['cells'][cell]['correct']}
                 for cell in cells}
    class_contrasts = {cell: {c: {a+'_minus_parent': records[a]['cells'][cell]['per_class'][c]-records['parent']['cells'][cell]['per_class'][c]
                                 for a in ['replay', 'repair']} |
                                {'repair_minus_replay': records['repair']['cells'][cell]['per_class'][c]-records['replay']['cells'][cell]['per_class'][c]}
                             for c in repair.CLASSES} for cell in cells}
    return {'records': records, 'model_count_contrasts': contrasts, 'per_class_count_contrasts': class_contrasts, 'no_bank_selection': True,
            'no_promotion': True, 'teacher_qualification': 'failed unchanged',
            'repair_v2_screen': 'failed unchanged', 'retrospective_not_new_confirmation': True,
            'protected_final_untouched': True}


def evaluate():
    import torch
    f, cells, plan, paths = check()
    if any((ROOT/n).exists() for n in ['started.json', 'failed.json', 'scores.npz', 'summary.json']):
        raise FileExistsError('Existing start/outcome/failure; no retry')
    write_new(ROOT/'started.json', {'freeze': digest(f), 'no_retry': True})
    arrays = {}; seconds = {}; replay_errors = {}
    with np.load(ROOT/'tokens.npz', allow_pickle=False) as ar, np.load(repair.ROOT/'scores.npz', allow_pickle=False) as previous:
        for arm in SPEC['models']:
            m = repair.load_model(paths[arm]); m.eval(); seconds[arm] = {}; replay_errors[arm] = {}
            for cell, pairs in plan.items():
                tok = {k: ar[cell+'_'+k] for k in ['input_ids', 'attention_mask', 'token_type_ids']}
                means, orders, elapsed = repair.forward(m, tok, len(pairs))
                arrays[arm+'_'+cell] = means; arrays[arm+'_'+cell+'_orders'] = orders; seconds[arm][cell] = elapsed
                if cell in ['old_old', 'new_new']:
                    prior = 'historical_eval' if cell == 'old_old' else 'new_eval'
                    replay_errors[arm][cell] = {'mean': float(np.max(np.abs(means-previous[arm+'_'+prior]))),
                        'directional': float(np.max(np.abs(orders-previous[arm+'_'+prior+'_orders'])))}
            del m; gc.collect(); torch.mps.empty_cache()
    np.savez_compressed(ROOT/'scores.npz', **arrays)
    # Persist evidence before a historical-replay failure can close the run.
    if any(error > 1e-4 for model in replay_errors.values() for cell in model.values() for error in cell.values()):
        raise ValueError('Diagonal historical replay exceeds frozen tolerance; scores preserved')
    out = summarize(cells, arrays)
    write_new(ROOT/'summary.json', {'freeze': digest(f), 'scores_sha256': sha(ROOT/'scores.npz'),
              'diagonal_replay_errors': replay_errors, 'active_forward_seconds': seconds, **out})


if __name__ == '__main__':
    p = argparse.ArgumentParser(); p.add_argument('stage', choices=['freeze', 'evaluate']); args = p.parse_args()
    try: globals()[args.stage]()
    except Exception as exc:
        if args.stage == 'evaluate' and not isinstance(exc, FileExistsError):
            write_new(ROOT/'failed.json', {'error': type(exc).__name__, 'message': str(exc)})
        raise
