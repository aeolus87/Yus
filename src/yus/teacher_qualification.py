"""One task-adapted joint-token teacher qualification, fitting partition only."""
import argparse
import gc
import importlib.metadata
import json
import math
import random
import time
import urllib.request
import warnings
from pathlib import Path

import numpy as np
from sklearn.exceptions import ConvergenceWarning
from sklearn.linear_model import LogisticRegression
from threadpoolctl import threadpool_limits

from . import pair_probe as old
from .benchmark import digest, write_new
from .projector_data import read, sha

ROOT = Path('benchmarks/runs/teacher-qualification-v1')
FREEZE = Path('benchmarks/models/teacher-qualification-v1-freeze.json')
BRIEF = Path('benchmarks/TEACHER_QUALIFICATION_V1_BRIEF.md')
RUBRIC = Path('benchmarks/teacher-qualification-v1-review-rubric.json')
MODEL = 'cross-encoder/ms-marco-MiniLM-L6-v2'
REVISION = '233902d25c440f23af6f7d6e94d2946bac0bee0a'
SNAPSHOT = Path.home()/'.cache/huggingface/hub/models--cross-encoder--ms-marco-MiniLM-L6-v2/snapshots'/REVISION
SPEC = {
    'model': MODEL, 'revision': REVISION, 'license': 'Apache-2.0 model-card declaration',
    'task': 'reference-supported held-root equality, not action equivalence/OOD rejection',
    'folds': 'same three label and canonical-endpoint folds as closed pair-probe-v1',
    'positive': 'exact parent hashed same-root reference',
    'hard': 'exact parent original-cosine nearest-other-root reference',
    'random_salt': 'yus-teacher-qualification-v1|random|',
    'random': 'min salted anchor-id|reference-id hash over different-root bank, independent of teacher',
    'duplicates': 'random==hard retained as two named strata/training roles; disclose overlap',
    'pair_order': 'train per-example seeded random order; inference average both raw-logit orders',
    'input': 'raw sentence pair, no instruction/root names; pretrained tokenizer special/type tokens',
    'max_length': 128, 'truncation': 'longest_first; any full pair over128 blocks run without repair',
    'batch': 16, 'steps': 500, 'seed': 87,
    'sampling': '8positive/4random/4hard per update; uniformly sample training roots then anchors, with replacement',
    'loss': 'mean BCEWithLogitsLoss, pretrained ranking head retained, all transformer/head weights updated',
    'optimizer': 'AdamW lr2e-5 weight_decay.01 betas(.9,.999) eps1e-8 foreach=False fused=False; no schedule',
    'clip': 1., 'dropout': 'checkpoint defaults .1; eager attention; float32 MPS',
    'selection': 'final step500 only; no validation/checkpoint/model/LR search',
    'control': 'weighted C1 lbfgs tol1e-4 maxiter5000 affine cosine, same train pairs; equal-root positive/negative weight, negative split half/half',
    'calibration': 'positive held calibration endpoints only; lower.05quantile, accept>=; no original calibration requests',
    'screen': {'each_stratum_mean_auc_gain_both': .05, 'each_stratum_mean_negative_reduction_both': .05,
               'each_fold_stratum': 'strictly positive AUC gain and negative reduction against both controls',
               'each_root_positive_retention': '>=.80 and >=max(raw_cosine,affine_control)-.10',
               'semantic': 'two fresh blinded AI reviews; unresolved operational ambiguity prevents operational/distillation endorsement'},
    'bootstrap': 2000, 'bootstrap_seed': 20261126, 'label_seed': 20261127,
    'calibration_resamples': 1000, 'calibration_seed': 20261128,
    'review_salt': 'yus-teacher-qualification-v1|blind|',
    'review': 'one test pair per held root and positive/random/hard stratum; two fresh text-only contexts; provisional operational judgments',
    'training_budget_seconds': 1800, 'inference_budget_seconds': 900,
    'pilot': 'first20updates of fold0 continued as same run; stop if projected1500-update optimization exceeds1800seconds',
    'no_student_training': True, 'no_development_ood_or_final_access': True, 'no_promotion': True,
}


def code_hash():
    return digest({n: sha(Path(__file__).parent/n) for n in
                   ['teacher_qualification.py', 'pair_probe.py', 'benchmark.py', 'projector_data.py', 'adequacy_data.py']})


def source():
    parent, rr, u, pp = old.check()
    return rr, u, pp, {'parent_freeze_sha256': digest(parent), 'parent_plan_sha256': digest(pp), 'source': parent['source']}


def expand(rr, u, pairs, references):
    out = []
    for positive, hard in zip(pairs[::2], pairs[1::2], strict=True):
        i = positive['anchor']
        others = [j for j in references if rr[j]['category'] != rr[i]['category']]
        j = min(others, key=lambda j: old.key(rr[i]['id']+'|'+rr[j]['id'], SPEC['random_salt']))
        out += [{**positive, 'stratum': 'positive'},
                {**positive, 'reference': j, 'target': 0, 'stratum': 'random'},
                {**hard, 'stratum': 'hard'}]
    return out


def plan(rr, u, pp):
    out = []
    for fold in pp:
        pairs = {k: expand(rr, u, fold['pairs'][k], fold['endpoints']['train_reference' if k == 'train' else 'held_reference'])
                 for k in ['train', 'test']}
        pairs['calibration'] = [{**p, 'stratum': 'positive'} for p in fold['pairs']['calibration'][::2]]
        out.append({**fold, 'pairs': pairs})
    return out


def asset_binding():
    files = ['config.json', 'model.safetensors', 'special_tokens_map.json', 'tokenizer.json', 'tokenizer_config.json', 'vocab.txt']
    return {n: {'sha256': sha(SNAPSHOT/n), 'bytes': (SNAPSHOT/n).stat().st_size} for n in files}


def tokenize(tokenizer, rr, pairs):
    a = [rr[p['anchor']]['text'] for p in pairs]; b = [rr[p['reference']]['text'] for p in pairs]
    lengths = [len(x) for x in tokenizer(a+b, b+a, truncation=False)['input_ids']]
    if max(lengths) > 128: raise ValueError('Pair truncation preflight failed; no repair')
    v = tokenizer(a+b, b+a, padding=True, truncation='longest_first', max_length=128, return_tensors='np')
    if set(v) != {'input_ids', 'token_type_ids', 'attention_mask'}: raise ValueError('Tokenizer schema differs')
    return {k: x.astype(np.int64) for k, x in v.items()}, {'n': len(pairs), 'maximum_full_tokens': max(lengths), 'truncated': 0}


def blind_sample(rr, pp):
    mapping = []; packet = []
    for fold in pp:
        pairs = fold['pairs']['test']
        for c in sorted(fold['held_labels']):
            for stratum in ['positive', 'random', 'hard']:
                ix = [i for i, p in enumerate(pairs) if p['anchor_root'] == c and p['stratum'] == stratum]
                ix.sort(key=lambda i: old.key(rr[pairs[i]['anchor']]['id']+'|'+rr[pairs[i]['reference']]['id']+'|'+stratum, SPEC['review_salt']))
                i = ix[0]; p = pairs[i]
                oid = old.key(str(fold['fold'])+'|'+str(i), SPEC['review_salt'])[:20]
                packet.append({'opaque_id': oid, 'sentence_a': rr[p['anchor']]['text'], 'sentence_b': rr[p['reference']]['text']})
                mapping.append({'opaque_id': oid, 'fold': fold['fold'], 'pair_index': i, **p})
    packet.sort(key=lambda p: p['opaque_id'])
    return packet, mapping


def validate_tokens(rr, pp):
    from transformers import AutoTokenizer
    tokenizer = AutoTokenizer.from_pretrained(SNAPSHOT, local_files_only=True)
    expected_keys = {f"{fold['fold']}_{part}_{k}" for fold in pp for part in fold['pairs']
                     for k in ['input_ids', 'attention_mask', 'token_type_ids']}
    with np.load(ROOT/'tokens.npz', allow_pickle=False) as archive:
        if set(archive.files) != expected_keys: raise ValueError('Token key coverage differs')
        audits = {}
        for fold in pp:
            fi = fold['fold']; audits[str(fi)] = {}
            for part, pairs in fold['pairs'].items():
                expected, audit = tokenize(tokenizer, rr, pairs); audits[str(fi)][part] = audit
                for k, v in expected.items():
                    actual = archive[f'{fi}_{part}_{k}']
                    if actual.dtype != np.int64 or actual.shape != v.shape or not np.array_equal(actual, v):
                        raise ValueError('Token contents/endpoints/order differ')
    if audits != read(ROOT/'prepared.json')['token_audits']: raise ValueError('Token audits differ')


def prepare():
    from transformers import AutoTokenizer
    if ROOT.exists() or FREEZE.exists(): raise FileExistsError('Already prepared')
    rr, u, parent, binding = source(); pp = plan(rr, u, parent)
    ROOT.mkdir(parents=True)
    url = f'https://huggingface.co/{MODEL}/raw/{REVISION}/README.md'
    with urllib.request.urlopen(url, timeout=30) as response: card = response.read()
    if b'license: apache-2.0' not in card: raise ValueError('Pinned license metadata differs')
    (ROOT/'model-card.md').write_bytes(card)
    tokenizer = AutoTokenizer.from_pretrained(SNAPSHOT, local_files_only=True)
    tokens = {}; audits = {}; overlaps = {}
    for fold in pp:
        fi = fold['fold']; audits[str(fi)] = {}; overlaps[str(fi)] = {}
        for part, pairs in fold['pairs'].items():
            v, audit = tokenize(tokenizer, rr, pairs)
            for k, x in v.items(): tokens[f'{fi}_{part}_{k}'] = x
            audits[str(fi)][part] = audit
            if part != 'calibration': overlaps[str(fi)][part] = sum(pairs[i+1]['reference'] == pairs[i+2]['reference'] for i in range(0, len(pairs), 3))
    np.savez_compressed(ROOT/'tokens.npz', **tokens)
    write_new(ROOT/'plan.json', pp)
    # No roots, strata, model scores or fitting indices in blind packet.
    packet, mapping = blind_sample(rr, pp)
    write_new(ROOT/'blind-pairs.json', packet); write_new(ROOT/'blind-mapping.json', mapping)
    write_new(ROOT/'prepared.json', {'source': binding, 'assets': asset_binding(), 'model_card_url': url,
              'model_card_sha256': sha(ROOT/'model-card.md'), 'plan_sha256': digest(pp), 'tokens_sha256': sha(ROOT/'tokens.npz'),
              'token_audits': audits, 'random_hard_overlaps': overlaps, 'blind_packet_sha256': digest(packet),
              'blind_mapping_sha256': digest(mapping), 'prepared_before_any_model_forward': True})


def freeze():
    rr, u, parent, binding = source(); pp = read(ROOT/'plan.json'); prepared = read(ROOT/'prepared.json')
    if pp != plan(rr, u, parent) or prepared['source'] != binding or prepared['assets'] != asset_binding():
        raise ValueError('Prepared sources/plan differ')
    validate_tokens(rr, pp)
    packet, mapping = blind_sample(rr, pp)
    if packet != read(ROOT/'blind-pairs.json') or mapping != read(ROOT/'blind-mapping.json'):
        raise ValueError('Blinded sample source membership differs')
    write_new(FREEZE, {'spec': SPEC, 'code_sha256': code_hash(), 'brief_sha256': sha(BRIEF),
                       'prepared_sha256': digest(prepared), 'review_rubric_sha256': sha(RUBRIC),
                       'packages': {n: importlib.metadata.version(n) for n in ['numpy', 'scikit-learn', 'torch', 'transformers']}})


def check():
    f = read(FREEZE); p = read(ROOT/'prepared.json'); rr, u, parent, binding = source(); pp = read(ROOT/'plan.json')
    if f['spec'] != SPEC or f['code_sha256'] != code_hash() or f['brief_sha256'] != sha(BRIEF) or f['prepared_sha256'] != digest(p) or f['review_rubric_sha256'] != sha(RUBRIC):
        raise ValueError('Freeze differs')
    if pp != plan(rr, u, parent) or digest(pp) != p['plan_sha256'] or binding != p['source'] or asset_binding() != p['assets']:
        raise ValueError('Source/plan/assets differ')
    if sha(ROOT/'tokens.npz') != p['tokens_sha256'] or sha(ROOT/'model-card.md') != p['model_card_sha256']:
        raise ValueError('Tokens/card changed')
    if digest(read(ROOT/'blind-pairs.json')) != p['blind_packet_sha256'] or digest(read(ROOT/'blind-mapping.json')) != p['blind_mapping_sha256']:
        raise ValueError('Blind sample changed')
    packet, mapping = blind_sample(rr, pp)
    if packet != read(ROOT/'blind-pairs.json') or mapping != read(ROOT/'blind-mapping.json'):
        raise ValueError('Blind source membership changed')
    validate_tokens(rr, pp)
    if f['packages'] != {n: importlib.metadata.version(n) for n in f['packages']}: raise ValueError('Packages differ')
    return f, rr, u, pp


def seal_reviews():
    f, _, _, _ = check(); packet = read(ROOT/'blind-pairs.json'); ids = {p['opaque_id'] for p in packet}; records = []
    for reviewer in ['a', 'b']:
        path = ROOT/f'review-{reviewer}.json'; r = read(path)
        if r['packet_sha256'] != digest(packet) or len(r['judgments']) != len(ids) or len({x['opaque_id'] for x in r['judgments']}) != len(ids) or {x['opaque_id'] for x in r['judgments']} != ids:
            raise ValueError('Incomplete/different blind review')
        for j in r['judgments']:
            if j['category'] not in ['same_action', 'different_action', 'ambiguous', 'context_missing'] or j['confidence'] not in ['low', 'medium', 'high'] or not isinstance(j['reason'], str) or not j['reason'].strip():
                raise ValueError('Review schema differs')
        records.append({'reviewer': reviewer, 'sha256': sha(path)})
    write_new(ROOT/'reviews-sealed.json', {'freeze_sha256': digest(f), 'records': records,
                                          'review_rubric_sha256': sha(RUBRIC),
                                          'no_teacher_fitting_or_scores': True})


def review_check(f):
    seal = read(ROOT/'reviews-sealed.json')
    if seal['freeze_sha256'] != digest(f) or seal['review_rubric_sha256'] != sha(RUBRIC) or [r['reviewer'] for r in seal['records']] != ['a', 'b']: raise ValueError('Review seal differs')
    for r in seal['records']:
        if sha(ROOT/f"review-{r['reviewer']}.json") != r['sha256']: raise ValueError('Blind review changed')
    return seal


def cosine(u, pairs):
    return np.asarray([u[p['anchor']] @ u[p['reference']] for p in pairs], dtype=np.float64)


def control_weights(pairs):
    counts = {c: sum(p['anchor_root'] == c and p['stratum'] == 'positive' for p in pairs) for c in {p['anchor_root'] for p in pairs}}
    w = np.asarray([(1. if p['target'] else .5)/counts[p['anchor_root']] for p in pairs])
    return w/w.mean()


def load_teacher():
    from transformers import AutoModelForSequenceClassification
    return AutoModelForSequenceClassification.from_pretrained(SNAPSHOT, local_files_only=True, attn_implementation='eager').to('mps')


def token_batch(tokens, indices):
    import torch
    length = int(tokens['attention_mask'][indices].sum(axis=1).max())
    return {k: torch.as_tensor(v[indices, :length], dtype=torch.long, device='mps') for k, v in tokens.items()}


def train():
    import torch
    from safetensors.torch import save_file
    f, _, u, pp = check(); review = review_check(f)
    if list(ROOT.glob('*-failed.json')) or any((ROOT/name).exists() for name in ['training.json', 'calibration-sealed.json', 'test-scores.npz', 'summary.json']):
        raise FileExistsError('No refit or downstream reuse')
    if list(ROOT.glob('fold*-weights.safetensors')): raise FileExistsError('Existing weights block refit')
    device = 'mps'
    if not torch.backends.mps.is_available(): raise RuntimeError('Frozen MPS device unavailable; no fallback')
    records = []; optimization_seconds = 0.
    with np.load(ROOT/'tokens.npz', allow_pickle=False) as archive:
        for fold in pp:
            fi = fold['fold']; pairs = fold['pairs']['train']; rng = random.Random(87); torch.manual_seed(87)
            model = load_teacher(); model.train()
            if model.config.num_hidden_layers != 6 or model.config.hidden_size != 384 or model.config.num_labels != 1:
                raise ValueError('Teacher config differs')
            parameter_count = sum(p.numel() for p in model.parameters())
            opt = torch.optim.AdamW(model.parameters(), lr=2e-5, weight_decay=.01, betas=(.9, .999), eps=1e-8, foreach=False, fused=False)
            tokens = {k: archive[f'{fi}_train_{k}'] for k in ['input_ids', 'token_type_ids', 'attention_mask']}
            labels = sorted(set(p['anchor_root'] for p in pairs))
            anchors = {c: [i for i, p in enumerate(pairs) if p['anchor_root'] == c and p['stratum'] == 'positive'] for c in labels}
            history = []; fold_seconds = 0.
            for step in range(1, 501):
                ix = []
                for offset in [0]*8+[1]*4+[2]*4:
                    i = rng.choice(anchors[rng.choice(labels)])+offset
                    ix.append(i+(len(pairs) if rng.random() < .5 else 0))
                rng.shuffle(ix)
                y = torch.tensor([pairs[i % len(pairs)]['target'] for i in ix], dtype=torch.float32, device=device)
                torch.mps.synchronize(); start = time.perf_counter()
                opt.zero_grad(set_to_none=True)
                z = model(**token_batch(tokens, ix)).logits[:, 0]
                loss = torch.nn.functional.binary_cross_entropy_with_logits(z, y)
                if not torch.isfinite(loss): raise ValueError('Nonfinite teacher loss')
                loss.backward(); grad = torch.nn.utils.clip_grad_norm_(model.parameters(), 1.)
                if not torch.isfinite(grad): raise ValueError('Nonfinite teacher gradient')
                opt.step(); torch.mps.synchronize(); elapsed = time.perf_counter()-start
                fold_seconds += elapsed; optimization_seconds += elapsed
                history.append({'step': step, 'loss': float(loss.detach().cpu()), 'gradient_norm': float(grad.cpu())})
                if fi == 0 and step == 20 and fold_seconds/20*1500 > 1800: raise RuntimeError('Same-run20step timing pilot exceeds budget')
                if optimization_seconds > 1800: raise RuntimeError('Optimization wall budget exhausted')
                if step % 100 == 0: print(json.dumps({'fold': fi, 'step': step, 'optimization_seconds': optimization_seconds}), flush=True)
            path = ROOT/f'fold{fi}-weights.safetensors'
            save_file({k: v.detach().cpu().contiguous() for k, v in model.state_dict().items()}, path)
            x = cosine(u, pairs); y = np.asarray([p['target'] for p in pairs])
            with warnings.catch_warnings():
                warnings.simplefilter('error', ConvergenceWarning)
                control = LogisticRegression(C=1., solver='lbfgs', tol=1e-4, max_iter=5000).fit(x[:, None], y, sample_weight=control_weights(pairs))
            if control.n_iter_[0] >= 5000 or control.classes_.tolist() != [0, 1]: raise ValueError('Control nonconvergence')
            records.append({'fold': fi, 'weights_sha256': sha(path), 'weights_bytes': path.stat().st_size,
                'parameters': parameter_count, 'steps': 500, 'optimization_seconds': fold_seconds, 'history': history,
                'control': {'coefficient': float(control.coef_[0, 0]), 'intercept': float(control.intercept_[0]), 'n_iter': int(control.n_iter_[0])}})
            write_new(ROOT/f'fold{fi}-training.json', records[-1])
            del model, opt, tokens; gc.collect(); torch.mps.empty_cache()
    write_new(ROOT/'training.json', {'freeze_sha256': digest(f), 'reviews_sha256': digest(review),
                                     'records': records, 'optimization_seconds': optimization_seconds})


def validate_training(f, pp):
    t = read(ROOT/'training.json')
    if t['freeze_sha256'] != digest(f) or t['reviews_sha256'] != digest(review_check(f)) or [r['fold'] for r in t['records']] != [0, 1, 2]:
        raise ValueError('Training seal differs')
    for r, fold in zip(t['records'], pp, strict=True):
        if r['steps'] != 500 or len(r['history']) != 500 or r['weights_sha256'] != sha(ROOT/f"fold{fold['fold']}-weights.safetensors"):
            raise ValueError('Trained weight/history differs')
        if not 0 < r['control']['n_iter'] < 5000 or not np.isfinite([r['control']['coefficient'], r['control']['intercept']]).all():
            raise ValueError('Control values differ')
    return t


def forward_pairs(fold, part, record, archive, remaining_budget):
    import torch
    from safetensors.torch import load_file
    model = load_teacher(); model.load_state_dict(load_file(ROOT/f"fold{fold['fold']}-weights.safetensors"), strict=True); model.eval()
    pairs = fold['pairs'][part]; tokens = {k: archive[f"{fold['fold']}_{part}_{k}"] for k in ['input_ids', 'token_type_ids', 'attention_mask']}
    outputs = []; seconds = 0.
    with torch.inference_mode():
        for start in range(0, 2*len(pairs), 32):
            if seconds >= remaining_budget: raise RuntimeError('Inference budget exhausted before batch')
            torch.mps.synchronize(); tick = time.perf_counter()
            v = model(**token_batch(tokens, list(range(start, min(start+32, 2*len(pairs)))))).logits[:, 0].detach().cpu().numpy()
            torch.mps.synchronize(); seconds += time.perf_counter()-tick
            if seconds > remaining_budget: raise RuntimeError('Inference budget exhausted after batch')
            outputs.append(v)
    logits = np.concatenate(outputs).astype(np.float64)
    if not np.isfinite(logits).all(): raise ValueError('Nonfinite teacher output')
    score = (logits[:len(pairs)]+logits[len(pairs):])/2
    del model, tokens; gc.collect(); torch.mps.empty_cache()
    return score, logits, seconds


def calibrate():
    f, _, u, pp = check(); t = validate_training(f, pp)
    if list(ROOT.glob('*-failed.json')) or any((ROOT/n).exists() for n in ['calibration-sealed.json', 'calibration-scores.npz', 'test-scores.npz', 'summary.json']): raise FileExistsError('Calibration/outcomes exist or prior failure')
    arrays = {}; records = []; seconds = 0.
    with np.load(ROOT/'tokens.npz', allow_pickle=False) as archive:
        for fold, tr in zip(pp, t['records'], strict=True):
            teacher, orders, elapsed = forward_pairs(fold, 'calibration', tr, archive, 900-seconds); seconds += elapsed
            cos = cosine(u, fold['pairs']['calibration']); sc = {'teacher': teacher, 'cosine': cos,
                'control': cos*tr['control']['coefficient']+tr['control']['intercept']}
            thresholds = {k: float(np.quantile(v, .05, method='lower')) for k, v in sc.items()}
            records.append({'fold': fold['fold'], 'positive_n': len(teacher), 'thresholds': thresholds,
                            'accepted': {k: int((v >= thresholds[k]).sum()) for k, v in sc.items()}})
            for k, v in sc.items(): arrays[f"{fold['fold']}_{k}"] = v
            arrays[f"{fold['fold']}_orders"] = orders
    if seconds > 900: raise RuntimeError('Calibration inference budget exhausted')
    np.savez_compressed(ROOT/'calibration-scores.npz', **arrays)
    write_new(ROOT/'calibration-sealed.json', {'freeze_sha256': digest(f), 'training_sha256': digest(t),
        'arrays_sha256': sha(ROOT/'calibration-scores.npz'), 'records': records, 'inference_seconds': seconds, 'test_scores_opened': False})


def metrics(pairs, scores, thresholds, stratum):
    records = []
    for c in sorted({p['anchor_root'] for p in pairs}):
        pi = [i for i, p in enumerate(pairs) if p['anchor_root'] == c and p['stratum'] == 'positive']
        ni = [i for i, p in enumerate(pairs) if p['anchor_root'] == c and p['stratum'] == stratum]
        r = {'label': c, 'anchors': len(pi)}
        for k, v in scores.items():
            r[k] = {'auc': old.auc(v[pi], v[ni]), 'negative_acceptance': float((v[ni] >= thresholds[k]).mean()),
                    'positive_acceptance': float((v[pi] >= thresholds[k]).mean())}
        records.append(r)
    return records


def summarize_review():
    mapping = read(ROOT/'blind-mapping.json'); reviews = {a: {j['opaque_id']: j for j in read(ROOT/f'review-{a}.json')['judgments']} for a in ['a', 'b']}
    categories = {}; discordant = []
    for m in mapping:
        a, b = [reviews[k][m['opaque_id']]['category'] for k in ['a', 'b']]
        key = m['stratum']+'|'+a+'|'+b; categories[key] = categories.get(key, 0)+1
        if a != b or a in ['ambiguous', 'context_missing'] or b in ['ambiguous', 'context_missing'] or (m['target'] == 1 and a != 'same_action') or (m['target'] == 0 and a != 'different_action'):
            discordant.append(m['opaque_id'])
    return {'sample_n': len(mapping), 'categories': categories, 'unresolved_or_root_action_discordance_ids': discordant,
            'operational_endorsement_blocked': bool(discordant), 'human_validated': False,
            'scope': 'Provisional text-only AI judgment, not corpus relabeling, independent gold, or population error rate'}


def validate_calibration(cal, t, pp, u):
    if [r['fold'] for r in cal['records']] != [0, 1, 2]: raise ValueError('Calibration fold coverage differs')
    keys = {f"{fold['fold']}_{k}" for fold in pp for k in ['teacher', 'cosine', 'control', 'orders']}
    with np.load(ROOT/'calibration-scores.npz', allow_pickle=False) as archive:
        if set(archive.files) != keys: raise ValueError('Calibration array coverage differs')
        for fold, tr, c in zip(pp, t['records'], cal['records'], strict=True):
            fi = fold['fold']; n = len(fold['pairs']['calibration'])
            orders = archive[f'{fi}_orders']; cos = cosine(u, fold['pairs']['calibration'])
            if orders.shape != (2*n,) or not np.isfinite(orders).all(): raise ValueError('Calibration order shape/values differ')
            expected = {'teacher': (orders[:n]+orders[n:])/2, 'cosine': cos,
                        'control': cos*tr['control']['coefficient']+tr['control']['intercept']}
            if c['fold'] != fi or c['positive_n'] != n or set(c['thresholds']) != set(expected) or set(c['accepted']) != set(expected):
                raise ValueError('Calibration schema/count differs')
            for k, e in expected.items():
                v = archive[f'{fi}_{k}']
                if v.shape != (n,) or not np.isfinite(v).all() or not np.array_equal(v, e): raise ValueError('Calibration source score replay differs')
                if c['thresholds'][k] != float(np.quantile(v, .05, method='lower')) or c['accepted'][k] != int((v >= c['thresholds'][k]).sum()):
                    raise ValueError('Calibration cutoff/count differs')


def evaluate():
    f, _, u, pp = check(); t = validate_training(f, pp); cal = read(ROOT/'calibration-sealed.json')
    if cal['freeze_sha256'] != digest(f) or cal['training_sha256'] != digest(t) or cal['arrays_sha256'] != sha(ROOT/'calibration-scores.npz') or cal['test_scores_opened']:
        raise ValueError('Calibration bindings differ')
    if list(ROOT.glob('*-failed.json')) or any((ROOT/n).exists() for n in ['test-scores.npz', 'summary.json']): raise FileExistsError('Test already opened or prior failure')
    validate_calibration(cal, t, pp, u)
    folds = []; arrays = {}; seconds = cal['inference_seconds']; anchor_effects = {s: [] for s in ['random', 'hard']}
    rng = np.random.default_rng(20261126)
    with np.load(ROOT/'tokens.npz', allow_pickle=False) as archive:
        for fold, tr, cr in zip(pp, t['records'], cal['records'], strict=True):
            teacher, orders, elapsed = forward_pairs(fold, 'test', tr, archive, 900-seconds); seconds += elapsed
            if seconds > 900: raise RuntimeError('Combined inference budget exhausted')
            cos = cosine(u, fold['pairs']['test']); scores = {'teacher': teacher, 'cosine': cos,
                'control': cos*tr['control']['coefficient']+tr['control']['intercept']}
            for k, v in scores.items(): arrays[f"{fold['fold']}_{k}"] = v
            arrays[f"{fold['fold']}_orders"] = orders
            record = {'fold': fold['fold'], 'strata': {}, 'test_anchors': len(teacher)//3}
            for stratum, offset in [('random', 1), ('hard', 2)]:
                rows = metrics(fold['pairs']['test'], scores, cr['thresholds'], stratum)
                mm = {k: old.macro(rows, k) for k in scores}
                effects = {name+'_vs_'+base: mm['teacher'][metric]-mm[base][metric] if metric == 'auc' else mm[base][metric]-mm['teacher'][metric]
                    for base in ['cosine', 'control'] for name, metric in [('auc_gain', 'auc'), ('negative_reduction', 'negative_acceptance')]}
                protection = {r['label']: r['teacher']['positive_acceptance'] >= .8 and r['teacher']['positive_acceptance'] >= max(r['cosine']['positive_acceptance'], r['control']['positive_acceptance'])-.1 for r in rows}
                record['strata'][stratum] = {'per_label': rows, 'macro': mm, 'effects': effects, 'every_effect_positive': all(v > 0 for v in effects.values()), 'positive_protection': protection}
                for r in rows:
                    ix = [i for i, p in enumerate(fold['pairs']['test']) if p['anchor_root'] == r['label'] and p['stratum'] == 'positive']
                    posix = np.asarray(ix); negix = posix+offset; n = len(posix); draw = rng.integers(n, size=(2000, n)); stats = {}
                    for k, v in scores.items():
                        d = v[posix, None]-v[negix][None, :]; matrix = (d > 0)+.5*(d == 0)
                        stats[k] = (np.asarray([matrix[np.ix_(q, q)].mean() for q in draw]), (v[negix] >= cr['thresholds'][k])[draw].mean(axis=1))
                    anchor_effects[stratum].append(np.column_stack([v for base in ['cosine', 'control'] for v in
                        [stats['teacher'][0]-stats[base][0], stats[base][1]-stats['teacher'][1]]]))
            record['order_gap'] = {'median_absolute': float(np.median(np.abs(orders[:len(teacher)]-orders[len(teacher):]))),
                                    'maximum_absolute': float(np.max(np.abs(orders[:len(teacher)]-orders[len(teacher):])))}
            folds.append(record)
    mean_effects = {s: {k: float(np.mean([v['strata'][s]['effects'][k] for v in folds])) for k in folds[0]['strata'][s]['effects']} for s in ['random', 'hard']}
    criteria = {s: {'mean_effects_at_least_05': all(v >= .05 for v in mean_effects[s].values()),
                    'every_fold_favorable': all(v['strata'][s]['every_effect_positive'] for v in folds),
                    'every_root_positive_protected': all(all(v['strata'][s]['positive_protection'].values()) for v in folds)} for s in ['random', 'hard']}
    columns = list(mean_effects['random']); uncertainty = {}; lrng = np.random.default_rng(20261127)
    for s in ['random', 'hard']:
        label_effects = np.asarray([[value for base in ['cosine', 'control'] for value in
                [r['teacher']['auc']-r[base]['auc'], r[base]['negative_acceptance']-r['teacher']['negative_acceptance']]]
                for v in folds for r in v['strata'][s]['per_label']])
        ix = lrng.integers(18, size=(2000, 18))
        uncertainty[s] = {'columns': columns, 'anchor_cluster_95': np.quantile(np.mean(anchor_effects[s], axis=0), [.025, .975], axis=0).tolist(),
                          'label_mixture_sensitivity_95': np.quantile(label_effects[ix].mean(axis=1), [.025, .975], axis=0).tolist()}
    sensitivity = {s: [] for s in ['random', 'hard']}; crng = np.random.default_rng(20261128)
    with np.load(ROOT/'calibration-scores.npz') as cc:
        for fold, record in zip(pp, cal['records'], strict=True):
            sc = {k: arrays[f"{fold['fold']}_{k}"] for k in ['teacher', 'cosine', 'control']}
            cal_sc = {k: cc[f"{fold['fold']}_{k}"] for k in sc}; n = len(cal_sc['teacher']); draw = crng.integers(n, size=(1000, n))
            temp = {s: [] for s in sensitivity}
            for ix in draw:
                th = {k: float(np.quantile(v[ix], .05, method='lower')) for k, v in cal_sc.items()}
                for s in temp:
                    rows = metrics(fold['pairs']['test'], sc, th, s); mm = {k: old.macro(rows, k) for k in sc}
                    temp[s].append([v for base in ['cosine', 'control'] for v in
                        [mm[base]['negative_acceptance']-mm['teacher']['negative_acceptance'], mm['teacher']['positive_acceptance']-mm[base]['positive_acceptance']]])
            for s in sensitivity: sensitivity[s].append(temp[s])
    np.savez_compressed(ROOT/'test-scores.npz', **arrays)
    semantic = summarize_review(); passed = all(all(c.values()) for c in criteria.values())
    write_new(ROOT/'summary.json', {'freeze_sha256': digest(f), 'training_sha256': digest(t), 'calibration_sha256': digest(cal),
        'test_scores_sha256': sha(ROOT/'test-scores.npz'), 'folds': folds, 'mean_effects': mean_effects, 'criteria': criteria,
        'numeric_qualification_pass': passed, 'semantic_review': semantic,
        'student_experiment_endorsed': passed and not semantic['operational_endorsement_blocked'],
        'uncertainty': uncertainty, 'uncertainty_scope': 'Conditional fixed weights/reference banks/pair mining; overlapping folds not independent seeds',
        'calibration_sensitivity': {s: np.quantile(np.mean(v, axis=0), [.025, .5, .975], axis=0).tolist() for s, v in sensitivity.items()},
        'calibration_sensitivity_columns': [v for b in ['cosine', 'control'] for v in ['negative_reduction_vs_'+b, 'positive_retention_difference_vs_'+b]],
        'optimization_seconds': t['optimization_seconds'], 'forward_seconds': seconds,
        'no_student_training': True, 'no_promotion': True, 'no_final_access': True})


if __name__ == '__main__':
    parser = argparse.ArgumentParser(); parser.add_argument('stage', choices=['prepare', 'freeze', 'seal-reviews', 'train', 'calibrate', 'evaluate'])
    args = parser.parse_args()
    with threadpool_limits(limits=1):
        try:
            {'prepare': prepare, 'freeze': freeze, 'seal-reviews': seal_reviews, 'train': train, 'calibrate': calibrate, 'evaluate': evaluate}[args.stage]()
        except Exception as error:
            marker = ROOT/({'train': 'training', 'calibrate': 'calibrate', 'evaluate': 'evaluate'}.get(args.stage, args.stage)+'-failed.json')
            if args.stage in ['train', 'calibrate', 'evaluate'] and ROOT.exists() and not marker.exists():
                write_new(marker, {'stage': args.stage, 'error_type': type(error).__name__, 'error': str(error), 'no_fallback': True})
            raise
