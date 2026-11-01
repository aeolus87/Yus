"""Mechanically corrected successor; identical scientific recipe to closed v1."""
import argparse
import gc
import hashlib
import importlib.metadata
import random
import time
from collections import Counter
from pathlib import Path

import numpy as np

from . import teacher_qualification as tq
from .adequacy_data import canonical
from .benchmark import digest, write_new
from .projector_data import read, sha
from .pair_batch import mixed_pair_batch

ROOT = Path('benchmarks/runs/operation-repair-v2')
FREEZE = Path('benchmarks/models/operation-repair-v2-freeze.json')
BRIEF = Path('benchmarks/OPERATION_REPAIR_V2_BRIEF.md')
TRAIN = Path('benchmarks/challenges/operation-repair-v1-train.json')
EVAL = Path('benchmarks/challenges/operation-repair-v1-eval.json')
ANCILLARY = [Path('research/YUS_OPERATION_REPAIR_PROPOSAL.md'), Path('research/YUS_OPERATION_REPAIR_CHALLENGE.md'),
             Path('benchmarks/operation-repair-v1-overlap-audit.json'), Path('benchmarks/operation-repair-v1-review-protocol.json')]
CLASSES = ['music_duration', 'timer_remaining', 'timer_create']
SPEC = {
    'parent_fold': 1, 'arms': ['parent', 'replay', 'repair'],
    'steps': 200, 'seed': 87, 'batch': 16, 'lr': 5e-6,
    'optimizer': 'AdamW, weight_decay .01, betas .9/.999, eps1e-8, foreach=False, fused=False',
    'loss': 'mean BCEWithLogitsLoss, all weights, grad clip1, no schedule',
    'repair_batch': '8 authored:4positive/4negative balanced random query class; 8 old replay:4positive/2random/2hard root-uniform',
    'control_batch': 'same first8 old replay draws; other8 independent old replay draws4positive/2random/2hard',
    'input': 'raw pairs, random direction at train; both-direction mean at evaluation; max128 no truncation',
    'selection': 'final200 only; no retries, tuning, early selection or promotion',
    'cutoff': -3.635312557220459,
    'gates': {'new_each_class_correct_min': 10, 'new_gain_vs_each_control_min': 6,
              'old_macro_auc_drop_max': .02, 'old_macro_negative_acceptance_increase_max': .02,
              'old_additional_positive_losses_per_root_max': 1,
              'same_parameters_and_serialized_bytes': True},
    'optimization_budget_seconds_per_arm': 300, 'forward_budget_seconds_per_batchset': 120,
    'timing': 'same new evaluation216pairs, batch32, bothorders; one warmup then5active-forward repeats per arm, descriptive only',
    'no_student_training': True, 'no_promotion': True, 'no_final_access': True,
}


def code_hash():
    return digest({n: sha(Path(__file__).parent/n) for n in
                   ['operation_repair_v2.py', 'pair_batch.py', 'teacher_qualification.py', 'pair_probe.py',
                    'benchmark.py', 'projector_data.py', 'adequacy_data.py']})


def items(d):
    return d['queries'] + d['references']


def validate_data(train, evaluation):
    for d, n in [(train, 72), (evaluation, 36)]:
        if d['class_order'] != CLASSES or len(d['queries']) != n or len(d['references']) != 6:
            raise ValueError('Authored coverage differs')
        if Counter(x['target'] for x in d['queries']) != Counter({c: n//3 for c in CLASSES}):
            raise ValueError('Unbalanced query classes')
        if Counter(x['target'] for x in d['references']) != Counter({c: 2 for c in CLASSES}):
            raise ValueError('Unbalanced reference classes')
        if any(not x['text'].strip() for x in items(d)):
            raise ValueError('Empty authored text')
    both = items(train)+items(evaluation)
    if len({x['id'] for x in both}) != len(both) or len({canonical(x['text']) for x in both}) != len(both):
        raise ValueError('Authored duplicate/leakage')
    old = read('benchmarks/challenges/operation-topic-v1.json')
    if {canonical(x['text']) for x in both} & {canonical(x['text']) for x in items(old)}:
        raise ValueError('Historical authored exact overlap')


def authored_pairs(d):
    return [{'a': q['text'], 'b': r['text'], 'target': int(q['target'] == r['target']),
             'anchor_root': q['target'], 'query_id': q['id'], 'reference_id': r['id']}
            for q in d['queries'] for r in d['references']]


def source():
    parent, rr, _, pp = tq.check()
    if sha(tq.ROOT/'fold1-weights.safetensors') != '4d5aeed4efbb55fbf75aa5060c72e8a8b5fae3d7328452bc3b9c4476775bbd06':
        raise ValueError('Parent weight identity differs')
    train, evaluation = read(TRAIN), read(EVAL)
    validate_data(train, evaluation)
    fold = pp[1]
    def raw(pairs):
        return [{**p, 'a': rr[p['anchor']]['text'], 'b': rr[p['reference']]['text']} for p in pairs]
    old = read('benchmarks/challenges/operation-topic-v1.json')
    plans = {'authored_train': authored_pairs(train), 'new_eval': authored_pairs(evaluation),
             'old_replay': raw(fold['pairs']['train']), 'broad_eval': raw(fold['pairs']['test']),
             'old_positive_calibration': raw(fold['pairs']['calibration']),
             'historical_eval': authored_pairs(old)}
    # Authored data may not reuse any permitted corpus fitting endpoint either.
    if {canonical(x['text']) for x in items(train)+items(evaluation)} & {canonical(x['text']) for x in rr}:
        raise ValueError('Authored/corpus exact overlap')
    binding = {'parent_freeze': digest(parent), 'parent_weights': sha(tq.ROOT/'fold1-weights.safetensors'),
               'parent_test_scores': sha(tq.ROOT/'test-scores.npz'), 'train_data': sha(TRAIN), 'eval_data': sha(EVAL),
               'historical_data': sha('benchmarks/challenges/operation-topic-v1.json')}
    return train, evaluation, plans, binding


def tokenize(pairs):
    from transformers import AutoTokenizer
    t = AutoTokenizer.from_pretrained(tq.SNAPSHOT, local_files_only=True)
    if t.pad_token_id != 0: raise ValueError('Pinned tokenizer padding ID differs')
    a = [p['a'] for p in pairs]; b = [p['b'] for p in pairs]
    length = max(map(len, t(a+b, b+a, truncation=False)['input_ids']))
    if length > 128: raise ValueError('Input truncation; no repair')
    return {k: v.astype(np.int64) for k, v in t(a+b, b+a, padding=True, return_tensors='np').items()}, length


def review_check(train, evaluation):
    packet = read(ROOT/'blind-labels.json'); mapping = read(ROOT/'blind-mapping.json')
    all_items = {x['id']: x for x in items(train)+items(evaluation)}
    byopaque = {x['opaque_id']: x['id'] for x in mapping}
    if len(mapping) != len(all_items) or len(byopaque) != len(all_items) or set(byopaque.values()) != set(all_items):
        raise ValueError('Review mapping coverage differs')
    if len(packet) != len(all_items) or {x['opaque_id'] for x in packet} != set(byopaque):
        raise ValueError('Review packet coverage differs')
    for x in packet:
        if set(x) != {'opaque_id', 'text'} or x['text'] != all_items[byopaque[x['opaque_id']]]['text']:
            raise ValueError('Review packet text differs')
    if read(ROOT/'contract.json') != train['contract'] or train['contract'] != evaluation['contract']:
        raise ValueError('Reviewed contract differs')
    reviews = {}
    for name in ['a', 'b']:
        review = read(ROOT/f'review-{name}.json'); js = review['judgments']
        if review['packet_sha256'] != digest(packet) or len(js) != len(all_items) or {j['opaque_id'] for j in js} != set(byopaque):
            raise ValueError('Incomplete blind review')
        for j in js:
            if j['label'] != all_items[byopaque[j['opaque_id']]]['target'] or j['confidence'] not in ['low', 'medium', 'high'] or not j['reason'].strip():
                raise ValueError('Unresolved authored label; stop before training')
        reviews[name] = sha(ROOT/f'review-{name}.json')
    return {'packet': digest(packet), 'mapping': digest(mapping), 'contract': digest(train['contract']),
            'reviews': reviews, 'n': len(all_items), 'human_validated': False}


def freeze():
    if FREEZE.exists() or (ROOT/'tokens.npz').exists(): raise FileExistsError('Already frozen')
    train, evaluation, plans, binding = source()
    review = review_check(train, evaluation); arrays = {}; lengths = {}
    for part, pairs in plans.items():
        tok, lengths[part] = tokenize(pairs)
        arrays.update({part+'_'+k: v for k, v in tok.items()})
    np.savez_compressed(ROOT/'tokens.npz', **arrays)
    write_new(ROOT/'plan.json', plans)
    write_new(FREEZE, {'spec': SPEC, 'code': code_hash(), 'brief': sha(BRIEF), 'binding': binding,
                      'ancillary': {str(p): sha(p) for p in ANCILLARY},
                      'plan': digest(plans), 'tokens': sha(ROOT/'tokens.npz'), 'lengths': lengths, 'review': review,
                      'packages': {n: importlib.metadata.version(n) for n in ['numpy', 'torch', 'transformers', 'safetensors']}})


def check():
    f = read(FREEZE); train, evaluation, plans, binding = source()
    if f['spec'] != SPEC or f['code'] != code_hash() or f['brief'] != sha(BRIEF) or f['binding'] != binding:
        raise ValueError('Freeze/source differs')
    if f['ancillary'] != {str(p): sha(p) for p in ANCILLARY}: raise ValueError('Prescore evidence changed')
    if f['plan'] != digest(plans) or read(ROOT/'plan.json') != plans or f['tokens'] != sha(ROOT/'tokens.npz'):
        raise ValueError('Plan/token binding differs')
    if f['review'] != review_check(train, evaluation) or f['packages'] != {n: importlib.metadata.version(n) for n in f['packages']}:
        raise ValueError('Review/packages differ')
    with np.load(ROOT/'tokens.npz', allow_pickle=False) as ar:
        keys = set()
        for part, pairs in plans.items():
            expected, length = tokenize(pairs)
            if length != f['lengths'][part]: raise ValueError('Token length differs')
            for k, v in expected.items():
                key = part+'_'+k; keys.add(key)
                if ar[key].dtype != np.int64 or not np.array_equal(ar[key], v): raise ValueError('Canonical token replay differs')
        if set(ar.files) != keys: raise ValueError('Token key coverage differs')
    return f, train, evaluation, plans


def old_draw(pairs, rng):
    labels = sorted({p['anchor_root'] for p in pairs})
    bases = {c: [i for i, p in enumerate(pairs) if p['anchor_root'] == c and p['stratum'] == 'positive'] for c in labels}
    return [rng.choice(bases[rng.choice(labels)])+offset for offset in [0]*4+[1]*2+[2]*2]


def training_schedule(plans, arm):
    shared = random.Random(87); extra = random.Random(88); direction = random.Random(89)
    shared_direction = random.Random(90)
    old = plans['old_replay']; authored = plans['authored_train']; schedule = []
    groups = {(c, y): [i for i, p in enumerate(authored) if p['anchor_root'] == c and p['target'] == y] for c in CLASSES for y in [0, 1]}
    for _ in range(200):
        batch = [('old_replay', i, shared_direction.random() < .5) for i in old_draw(old, shared)]
        if arm == 'replay': other = [('old_replay', i) for i in old_draw(old, extra)]
        elif arm == 'repair': other = [('authored_train', extra.choice(groups[extra.choice(CLASSES), y])) for y in [1]*4+[0]*4]
        else: raise ValueError('Unknown training arm')
        batch += [(part, i, direction.random() < .5) for part, i in other]
        extra.shuffle(batch)
        schedule.append(batch)
    return schedule


def load_model(path):
    import torch
    from safetensors.torch import load_file
    m = tq.load_teacher(); m.load_state_dict(load_file(path), strict=True)
    if (m.config.num_hidden_layers, m.config.hidden_size, m.config.num_labels) != (6, 384, 1) or sum(p.numel() for p in m.parameters()) != 22713601:
        raise ValueError('Architecture/parameter count differs')
    if not all(bool(torch.isfinite(p).all()) for p in m.parameters()): raise ValueError('Nonfinite model weights')
    return m


def tensor_fingerprint(model):
    return digest({k: hashlib.sha256(v.detach().cpu().contiguous().numpy().tobytes()).hexdigest()
                   for k, v in model.state_dict().items()})


def guard(names):
    if list(ROOT.glob('*failed.json')) or any((ROOT/n).exists() for n in names):
        raise FileExistsError('Existing outcome/failure; no retries')


def training_arrays(archive, plans, batch):
    values = mixed_pair_batch(archive, {part: len(pairs) for part, pairs in plans.items()}, batch, pad_token_id=0)
    labels = np.asarray([plans[part][i]['target'] for part, i, _ in batch], dtype=np.float32)
    return values, labels


def train():
    import torch
    from safetensors.torch import save_file
    f, _, _, plans = check()
    guard(['train-started.json', 'training.json', 'scores.npz', 'summary.json', 'replay-weights.safetensors', 'repair-weights.safetensors'])
    if not torch.backends.mps.is_available(): raise RuntimeError('MPS required; no fallback')
    write_new(ROOT/'train-started.json', {'freeze': digest(f), 'no_retry': True})
    records = []
    with np.load(ROOT/'tokens.npz', allow_pickle=False) as ar:
        for arm in ['replay', 'repair']:
            torch.manual_seed(87); m = load_model(tq.ROOT/'fold1-weights.safetensors'); m.train()
            initial_fingerprint = tensor_fingerprint(m)
            opt = torch.optim.AdamW(m.parameters(), lr=5e-6, weight_decay=.01, betas=(.9,.999), eps=1e-8, foreach=False, fused=False)
            schedule = training_schedule(plans, arm); history = []; seconds = 0.
            for step, batch in enumerate(schedule, 1):
                assembled, labels = training_arrays(ar, plans, batch)
                tokens = {k: torch.as_tensor(v, dtype=torch.long, device='mps') for k, v in assembled.items()}
                y = torch.as_tensor(labels, dtype=torch.float32, device='mps')
                torch.mps.synchronize(); tick = time.perf_counter(); opt.zero_grad(set_to_none=True)
                z = m(**tokens).logits[:,0]; loss = torch.nn.functional.binary_cross_entropy_with_logits(z,y)
                if not torch.isfinite(loss): raise ValueError('Nonfinite loss')
                loss.backward(); grad = torch.nn.utils.clip_grad_norm_(m.parameters(),1.)
                if not torch.isfinite(grad): raise ValueError('Nonfinite gradient')
                opt.step(); torch.mps.synchronize(); seconds += time.perf_counter()-tick
                if seconds > 300: raise RuntimeError('Optimization budget exceeded')
                history.append({'step':step,'loss':float(loss.detach().cpu()),'gradient_norm':float(grad.cpu())})
            path = ROOT/f'{arm}-weights.safetensors'
            save_file({k:v.detach().cpu().contiguous() for k,v in m.state_dict().items()},path)
            records.append({'arm':arm,'initial_weights_sha256':f['binding']['parent_weights'],'initial_tensor_fingerprint':initial_fingerprint,
                            'weights_sha256':sha(path),'bytes':path.stat().st_size,'parameters':sum(p.numel() for p in m.parameters()),
                            'schedule_sha256':digest(schedule),'history':history,'optimization_seconds':seconds})
            write_new(ROOT/f'{arm}-training.json',records[-1])
            print({'arm':arm,'steps':200,'optimization_seconds':seconds},flush=True)
            del m,opt;gc.collect();torch.mps.empty_cache()
    write_new(ROOT/'training.json',{'freeze':digest(f),'records':records})


def forward(m, tokens, n):
    import torch
    out=[];seconds=0.
    with torch.inference_mode():
        for start in range(0,2*n,32):
            torch.mps.synchronize();tick=time.perf_counter()
            out.append(m(**tq.token_batch(tokens,list(range(start,min(start+32,2*n))))).logits[:,0].detach().cpu().numpy())
            torch.mps.synchronize();seconds+=time.perf_counter()-tick
            if seconds>120:raise RuntimeError('Forward budget exceeded')
    orders=np.concatenate(out).astype(np.float64)
    if not np.isfinite(orders).all():raise ValueError('Nonfinite scores')
    return (orders[:n]+orders[n:])/2,orders,seconds


def classify(d, scores):
    values=np.asarray(scores).reshape(len(d['queries']),6)
    cs=np.column_stack([values[:,[i for i,r in enumerate(d['references']) if r['target']==c]].mean(axis=1) for c in CLASSES])
    pred=cs.argmax(axis=1);correct=[CLASSES[i]==q['target'] for i,q in zip(pred,d['queries'],strict=True)]
    groups={key:{str(value):{'n':sum(q.get(key)==value for q in d['queries']),
                            'correct':sum(ok for ok,q in zip(correct,d['queries'],strict=True) if q.get(key)==value)}
                 for value in sorted({q[key] for q in d['queries'] if key in q}, key=str)}
            for key in ['family','context','background','speech_form'] if any(key in q for q in d['queries'])}
    return {'correct':sum(correct),'n':len(correct),'per_class':{c:sum(ok for ok,q in zip(correct,d['queries'],strict=True) if q['target']==c) for c in CLASSES},
            'groups':groups,
            'rows':[{'id':q['id'],'target':q['target'],'predicted':CLASSES[int(p)],'class_scores':list(map(float,v)),
                     'target_margin':float(v[CLASSES.index(q['target'])]-np.delete(v,CLASSES.index(q['target'])).max())} for q,p,v in zip(d['queries'],pred,cs,strict=True)],
            'same_pairs_accepted':int((values[np.asarray([[q['target']==r['target'] for r in d['references']] for q in d['queries']])]>=SPEC['cutoff']).sum()),
            'different_pairs_accepted':int((values[np.asarray([[q['target']!=r['target'] for r in d['references']] for q in d['queries']])]>=SPEC['cutoff']).sum())}


def broad(pairs,scores):
    result={}
    for stratum in ['random','hard']:
        rows=tq.metrics(pairs,{'model':scores},{'model':SPEC['cutoff']},stratum)
        result[stratum]={'per_label':rows,'macro':tq.old.macro(rows,'model')}
    return result


def gates(records):
    base=records['parent'];repair=records['repair'];control=records['replay']
    g={'new_each_class':all(v>=10 for v in repair['new']['per_class'].values()),
       'new_gain_parent':repair['new']['correct']-base['new']['correct']>=6,
       'new_gain_replay':repair['new']['correct']-control['new']['correct']>=6,
       'same_parameters_and_bytes':all(records[a]['parameters']==base['parameters'] and records[a]['bytes']==base['bytes'] for a in ['replay','repair'])}
    for s in ['random','hard']:
        a=repair['broad'][s];b=base['broad'][s]
        g[s+'_auc_preserved']=a['macro']['auc']>=b['macro']['auc']-.02-1e-12
        g[s+'_negative_acceptance_preserved']=a['macro']['negative_acceptance']<=b['macro']['negative_acceptance']+.02+1e-12
        # Count actual newly lost parent-accepted positives; gains cannot hide losses.
        g[s+'_positive_preserved']=all(v<=1 for v in repair['new_positive_losses_by_root'].values())
    return g


def evaluate():
    import torch
    f,_,evaluation,plans=check();guard(['evaluate-started.json','scores.npz','summary.json'])
    training=read(ROOT/'training.json')
    if training['freeze']!=digest(f) or [r['arm'] for r in training['records']]!=['replay','repair']:raise ValueError('Training binding differs')
    for r in training['records']:
        if (r['weights_sha256']!=sha(ROOT/f"{r['arm']}-weights.safetensors") or [h['step'] for h in r['history']]!=list(range(1,201))
            or not np.isfinite([[h['loss'],h['gradient_norm']] for h in r['history']]).all()
            or r['initial_weights_sha256']!=f['binding']['parent_weights'] or r['schedule_sha256']!=digest(training_schedule(plans,r['arm']))):
            raise ValueError('Training trajectory binding differs')
    initial=load_model(tq.ROOT/'fold1-weights.safetensors');fingerprint=tensor_fingerprint(initial)
    del initial;gc.collect();torch.mps.empty_cache()
    if any(r['initial_tensor_fingerprint']!=fingerprint for r in training['records']):raise ValueError('Initial tensor state differs')
    write_new(ROOT/'evaluate-started.json', {'freeze': digest(f), 'training': digest(training), 'no_retry': True})
    arrays={};records={};old=read('benchmarks/challenges/operation-topic-v1.json')
    with np.load(ROOT/'tokens.npz',allow_pickle=False) as ar:
        for arm in SPEC['arms']:
            path=tq.ROOT/'fold1-weights.safetensors' if arm=='parent' else ROOT/f'{arm}-weights.safetensors'
            m=load_model(path);m.eval();record={'parameters':sum(p.numel() for p in m.parameters()),'bytes':path.stat().st_size,'weights_sha256':sha(path),'forward_seconds':{}}
            for part in ['new_eval','broad_eval','historical_eval','old_positive_calibration']:
                tok={k:ar[part+'_'+k] for k in ['input_ids','attention_mask','token_type_ids']}
                means,orders,seconds=forward(m,tok,len(plans[part]));arrays[arm+'_'+part]=means;arrays[arm+'_'+part+'_orders']=orders
                record['forward_seconds'][part]=seconds
                if part=='old_positive_calibration':
                    record['old_positive_calibration']={'n':len(means),'accepted':int((means>=SPEC['cutoff']).sum()),'median_score':float(np.median(means)),'no_recalibration':True}
                else:
                    record[{'new_eval':'new','broad_eval':'broad','historical_eval':'historical'}[part]]=broad(plans[part],means) if part=='broad_eval' else classify(evaluation if part=='new_eval' else old,means)
            tok={k:ar['new_eval_'+k] for k in ['input_ids','attention_mask','token_type_ids']}
            forward(m,tok,len(plans['new_eval'])) # explicit timing warmup, not selected or retained
            record['timing_repeats_seconds']=[forward(m,tok,len(plans['new_eval']))[2] for _ in range(5)]
            record['timing_median_seconds']=float(np.median(record['timing_repeats_seconds']))
            parent=arrays['parent_broad_eval'];current=arrays[arm+'_broad_eval'];pp=plans['broad_eval']
            record['new_positive_losses_by_root']={c:int(sum(p['stratum']=='positive' and p['anchor_root']==c and parent[i]>=SPEC['cutoff'] and current[i]<SPEC['cutoff'] for i,p in enumerate(pp))) for c in sorted({p['anchor_root'] for p in pp})}
            records[arm]=record
            del m;gc.collect();torch.mps.empty_cache()
    with np.load(tq.ROOT/'test-scores.npz',allow_pickle=False) as parent:
        replay_error=float(np.max(np.abs(arrays['parent_broad_eval']-parent['1_teacher'])))
    np.savez_compressed(ROOT/'scores.npz',**arrays)
    if replay_error>1e-4:raise ValueError('Parent historical replay differs beyond tolerance; arrays preserved')
    decisions=gates(records)
    write_new(ROOT/'summary.json',{'freeze':digest(f),'training':digest(training),'scores_sha256':sha(ROOT/'scores.npz'),
              'records':records,'gates':decisions,'repair_screen_pass':all(decisions.values()),'parent_replay_max_absolute_error':replay_error,
              'no_promotion':True,'teacher_qualification':'failed, unchanged; this is a repair-feasibility screen',
              'no_student_training':True,'protected_final_untouched':True})


if __name__=='__main__':
    parser=argparse.ArgumentParser();parser.add_argument('stage',choices=['freeze','train','evaluate']);args=parser.parse_args()
    try:globals()[args.stage]()
    except Exception as exc:
        if args.stage in ['train','evaluate'] and not isinstance(exc,FileExistsError):
            write_new(ROOT/f'{args.stage}-failed.json',{'error':type(exc).__name__,'message':str(exc)})
        raise
