"""Retrospective fixed-teacher reference-dependence diagnostic; no repair."""
import argparse
import importlib.metadata
import time
from collections import Counter
from pathlib import Path

import numpy as np
from threadpoolctl import threadpool_limits

from . import teacher_qualification as tq
from .benchmark import digest, write_new
from .projector_data import read, sha

ROOT = Path('benchmarks/runs/music-reference-v1')
FREEZE = Path('benchmarks/models/music-reference-v1-freeze.json')
BRIEF = Path('benchmarks/MUSIC_REFERENCE_V1_BRIEF.md')
LABEL = 'IN:GET_TRACK_INFO_MUSIC'
SPEC = {'teacher_fold': 1, 'queries': 'all15held music test anchors, parent positive-row order',
        'references': 'all205held references from same fold, ascending original fitting index',
        'score': 'same fixed weights, raw pair input and mean of both directional logits',
        'threshold': 'unchanged parent fold1 positive-calibration cutoff',
        'replay_tolerance': 1e-4, 'batch': 32, 'forward_budget_seconds': 120,
        'percentile': '(count same-root scores lower + .5*count equal)/18',
        'top1_tie': 'first ascending original fitting index',
        'row_wide_failure': 'no same-root reference accepted at original cutoff',
        'reference_sensitive': 'at least one accepted and at least one rejected same-root reference',
        'oracle': 'best same-root reference uses gold class and is not a deployable selection rule',
        'scope': 'one fixed15query/205reference grid, retrospective fitting-only diagnostic, no independent pair inference',
        'no_training': True, 'no_threshold_change': True, 'no_facet_bins': True,
        'no_new_candidate': True, 'no_final_access': True, 'no_promotion': True}


def code_hash():
    return digest({n: sha(Path(__file__).parent/n) for n in
                   ['music_reference.py', 'teacher_qualification.py', 'pair_probe.py', 'benchmark.py', 'projector_data.py', 'adequacy_data.py']})


def source():
    f, rr, u, pp = tq.check(); training = tq.validate_training(f, pp)
    cal = read(tq.ROOT/'calibration-sealed.json'); summary = read(tq.ROOT/'summary.json')
    if cal['arrays_sha256'] != sha(tq.ROOT/'calibration-scores.npz'): raise ValueError('Saved calibration arrays differ')
    tq.validate_calibration(cal, training, pp, u)
    if summary['freeze_sha256'] != digest(f) or summary['training_sha256'] != digest(training) or summary['calibration_sha256'] != digest(cal) or summary['test_scores_sha256'] != sha(tq.ROOT/'test-scores.npz'):
        raise ValueError('Closed parent outcome bindings differ')
    fold = pp[1]; pairs = fold['pairs']['test']
    queries = [p['anchor'] for p in pairs if p['anchor_root'] == LABEL and p['stratum'] == 'positive']
    refs = sorted(fold['endpoints']['held_reference'])
    if len(queries) != 15 or len(set(queries)) != 15 or len(refs) != 205 or sum(rr[j]['category'] == LABEL for j in refs) != 18:
        raise ValueError('Fixed diagnostic cohort differs')
    if set(queries)&set(refs): raise ValueError('Query/reference endpoint overlap')
    original = [{'parent_pair_index': i, 'row': queries.index(p['anchor']), 'column': refs.index(p['reference']), 'stratum': p['stratum']}
                for i, p in enumerate(pairs) if p['anchor_root'] == LABEL]
    if len(original) != 45: raise ValueError('Original cell coverage differs')
    plan = {'queries': queries, 'references': refs, 'reference_root_counts': dict(Counter(rr[j]['category'] for j in refs)),
            'original_cells': original, 'threshold': cal['records'][1]['thresholds']['teacher'],
            'pairs': [{'anchor': i, 'reference': j} for i in queries for j in refs]}
    binding = {'parent_freeze_sha256': digest(f), 'training_sha256': digest(training), 'calibration_sha256': digest(cal),
               'parent_summary_sha256': digest(summary), 'parent_test_scores_sha256': sha(tq.ROOT/'test-scores.npz'),
               'weights_sha256': training['records'][1]['weights_sha256'], 'fit_rows_sha256': digest(rr)}
    return rr, plan, binding


def saved_diagnosis(rr, plan):
    fold = read(tq.ROOT/'plan.json')[1]; cal = read(tq.ROOT/'calibration-sealed.json')['records'][1]
    records = []; th = plan['threshold']
    with np.load(tq.ROOT/'test-scores.npz', allow_pickle=False) as z:
        values = z['1_teacher']; orders = z['1_orders']; n = len(values)
        for cell in plan['original_cells']:
            if cell['stratum'] != 'positive': continue
            i = cell['parent_pair_index']; p = fold['pairs']['test'][i]; a, b = rr[p['anchor']], rr[p['reference']]
            records.append({'anchor_id': a['id'], 'reference_id': b['id'], 'anchor_text_sha256': digest(a['text']),
                'reference_text_sha256': digest(b['text']), 'score': float(values[i]), 'margin_to_cutoff': float(values[i]-th),
                'order_logits': [float(orders[i]), float(orders[n+i])],
                'orders_accepted': [bool(orders[i] >= th), bool(orders[n+i] >= th)], 'accepted': bool(values[i] >= th)})
    with np.load(tq.ROOT/'calibration-scores.npz', allow_pickle=False) as z:
        values = z['1_teacher']; ix = [i for i,p in enumerate(fold['pairs']['calibration']) if p['anchor_root'] == LABEL]
        cv = values[ix]
    return {'threshold': th, 'music_reference_n': 18, 'music_calibration_n': len(cv),
            'music_calibration_accepted': int((cv >= th).sum()), 'music_calibration_median': float(np.median(cv)),
            'test_positive_median': float(np.median([r['score'] for r in records])), 'test_positive_records': records,
            'rejected_n': sum(not r['accepted'] for r in records),
            'rejected_straddling_orders': sum(not r['accepted'] and any(r['orders_accepted']) for r in records),
            'scope': 'Saved outcomes only; no causal claim, relabeling or threshold adjustment'}


def freeze():
    from transformers import AutoTokenizer
    if ROOT.exists() or FREEZE.exists(): raise FileExistsError('Diagnostic already prepared')
    rr, plan, binding = source(); tokenizer = AutoTokenizer.from_pretrained(tq.SNAPSHOT, local_files_only=True)
    tokens, audit = tq.tokenize(tokenizer, rr, plan['pairs'])
    ROOT.mkdir(parents=True)
    np.savez_compressed(ROOT/'tokens.npz', **tokens)
    write_new(ROOT/'plan.json', plan); write_new(ROOT/'saved-diagnosis.json', saved_diagnosis(rr, plan))
    write_new(FREEZE, {'spec': SPEC, 'source': binding, 'plan_sha256': digest(plan),
        'tokens_sha256': sha(ROOT/'tokens.npz'), 'token_audit': audit, 'saved_diagnosis_sha256': sha(ROOT/'saved-diagnosis.json'),
        'code_sha256': code_hash(), 'brief_sha256': sha(BRIEF),
        'packages': {n: importlib.metadata.version(n) for n in ['numpy', 'torch', 'transformers']}})


def check():
    from transformers import AutoTokenizer
    f = read(FREEZE); rr, plan, binding = source()
    if f['spec'] != SPEC or f['source'] != binding or f['plan_sha256'] != digest(plan) or read(ROOT/'plan.json') != plan or f['code_sha256'] != code_hash() or f['brief_sha256'] != sha(BRIEF): raise ValueError('Diagnostic freeze differs')
    if f['tokens_sha256'] != sha(ROOT/'tokens.npz') or f['saved_diagnosis_sha256'] != sha(ROOT/'saved-diagnosis.json'): raise ValueError('Prepared artifacts differ')
    if f['packages'] != {n: importlib.metadata.version(n) for n in f['packages']}: raise ValueError('Packages differ')
    tokenizer = AutoTokenizer.from_pretrained(tq.SNAPSHOT, local_files_only=True)
    expected, audit = tq.tokenize(tokenizer, rr, plan['pairs'])
    with np.load(ROOT/'tokens.npz', allow_pickle=False) as z:
        if set(z.files) != set(expected) or audit != f['token_audit'] or any(z[k].dtype != np.int64 or z[k].shape != v.shape or not np.array_equal(z[k],v) for k,v in expected.items()): raise ValueError('Source token replay differs')
    return f, rr, plan


def grid_summary(scores, orders, rr, plan):
    if scores.shape != (15,205) or orders.shape != (2,15,205) or not np.isfinite(scores).all() or not np.isfinite(orders).all() or not np.array_equal(scores,orders.mean(axis=0)):
        raise ValueError('Grid shape/mean/finite values differ')
    labels = np.asarray([rr[j]['category'] for j in plan['references']]); same = labels == LABEL; th = plan['threshold']
    originals = {c['row']: c for c in plan['original_cells'] if c['stratum'] == 'positive'}
    records = []
    for row, i in enumerate(plan['queries']):
        v = scores[row]; sv = v[same]; nv = v[~same]; c = originals[row]['column']; original = v[c]
        best = int(v.argmax()); best_same = int(np.where(same,v,-np.inf).argmax()); best_other = int(np.where(~same,v,-np.inf).argmax())
        counts = {label: {'n': int((labels == label).sum()), 'accepted': int((v[labels == label] >= th).sum()),
                         'minimum': float(v[labels == label].min()), 'median': float(np.median(v[labels == label])), 'maximum': float(v[labels == label].max())} for label in sorted(set(labels))}
        records.append({'anchor_id': rr[i]['id'], 'anchor_text_sha256': digest(rr[i]['text']),
            'original_positive_reference_id': rr[plan['references'][c]]['id'], 'original_positive_score': float(original), 'original_positive_accepted': bool(original >= th),
            'original_positive_same_root_midrank_percentile': float(((sv < original).sum()+.5*(sv == original).sum())/18),
            'same_root_n': 18, 'same_root_accepted': int((sv >= th).sum()), 'other_root_n':187, 'other_root_accepted': int((nv >= th).sum()),
            'same_root_minimum': float(sv.min()), 'same_root_median': float(np.median(sv)), 'same_root_maximum': float(sv.max()),
            'row_wide_same_root_failure': bool((sv < th).all()), 'reference_sensitive': bool((sv >= th).any() and (sv < th).any()),
            'gold_assisted_best_same_reference_id': rr[plan['references'][best_same]]['id'],
            'highest_other_reference_id': rr[plan['references'][best_other]]['id'],
            'top1_reference_id': rr[plan['references'][best]]['id'], 'top1_root': str(labels[best]), 'top1_same_root': bool(same[best]),
            'per_reference_root': counts, 'directional_absolute_gap_median': float(np.median(np.abs(orders[0,row]-orders[1,row]))),
            'directional_cutoff_disagreements': int(((orders[0,row] >= th) != (orders[1,row] >= th)).sum())})
    failed = [r for r in records if not r['original_positive_accepted']]
    return {'queries': records, 'same_root_pairs':270, 'other_root_pairs':2805,
        'same_root_accepted': int((scores[:,same] >= th).sum()), 'other_root_accepted': int((scores[:,~same] >= th).sum()),
        'original_rejected_n':len(failed), 'original_rejected_with_accepted_same_reference':sum(r['same_root_accepted'] > 0 for r in failed),
        'original_rejected_row_wide':sum(r['row_wide_same_root_failure'] for r in failed),
        'reference_sensitive_queries':sum(r['reference_sensitive'] for r in records),
        'queries_with_any_other_root_accepted':sum(r['other_root_accepted'] > 0 for r in records),
        'top1_same_root_queries':sum(r['top1_same_root'] for r in records),
        'scope':SPEC['scope'], 'gold_assisted_coverage_not_a_fix':True, 'no_requalification':True}


def evaluate():
    import torch
    from safetensors.torch import load_file
    f, rr, plan = check()
    if any((ROOT/n).exists() for n in ['scores.npz','summary.json','evaluation-failed.json']): raise FileExistsError('Grid already evaluated/failed')
    if not torch.backends.mps.is_available(): raise RuntimeError('Frozen MPS device unavailable')
    model = tq.load_teacher(); model.load_state_dict(load_file(tq.ROOT/'fold1-weights.safetensors'),strict=True); model.eval()
    logits = []; seconds = 0.; n = len(plan['pairs'])
    with np.load(ROOT/'tokens.npz',allow_pickle=False) as z, torch.inference_mode():
        tokens = {k:z[k] for k in z.files}
        for start in range(0,2*n,32):
            if seconds >= 120: raise RuntimeError('Forward budget exhausted')
            torch.mps.synchronize(); tick=time.perf_counter()
            out=model(**tq.token_batch(tokens,list(range(start,min(start+32,2*n))))).logits[:,0].detach().cpu().numpy()
            torch.mps.synchronize(); seconds+=time.perf_counter()-tick
            if seconds > 120: raise RuntimeError('Forward budget exhausted')
            logits.append(out)
    orders=np.concatenate(logits).astype(np.float64).reshape(2,15,205); scores=orders.mean(axis=0)
    with np.load(tq.ROOT/'test-scores.npz',allow_pickle=False) as z:
        original_scores=z['1_teacher']; original_orders=z['1_orders'].reshape(2,-1)
        replay=[]
        for c in plan['original_cells']:
            i,r,k=c['parent_pair_index'],c['row'],c['column']
            replay += [abs(float(scores[r,k]-original_scores[i])), *np.abs(orders[:,r,k]-original_orders[:,i]).tolist()]
    maximum_error=max(replay)
    # Preserve scored evidence even if cross-batch replay fails; no retry/fallback.
    np.savez_compressed(ROOT/'scores.npz',scores=scores,orders=orders)
    if maximum_error > 1e-4: raise ValueError('Original45cell replay exceeds fixed tolerance')
    summary=grid_summary(scores,orders,rr,plan)
    write_new(ROOT/'summary.json',{'freeze_sha256':digest(f),'arrays_sha256':sha(ROOT/'scores.npz'),
        'original_cells_replayed':45,'maximum_replay_error':maximum_error,'forward_seconds':seconds,
        **summary,'no_training':True,'no_threshold_change':True,'no_final_access':True,'no_promotion':True})


if __name__=='__main__':
    parser=argparse.ArgumentParser();parser.add_argument('stage',choices=['freeze','evaluate']);args=parser.parse_args()
    with threadpool_limits(limits=1):
        try:{'freeze':freeze,'evaluate':evaluate}[args.stage]()
        except Exception as error:
            if args.stage=='evaluate' and ROOT.exists() and not (ROOT/'evaluation-failed.json').exists():
                write_new(ROOT/'evaluation-failed.json',{'error_type':type(error).__name__,'error':str(error),'no_retry':True})
            raise
