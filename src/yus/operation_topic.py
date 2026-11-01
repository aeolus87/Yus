"""Authored operation/topic contrasts under a fixed, unqualified teacher."""
import argparse
import importlib.metadata
import time
from collections import Counter
from pathlib import Path

import numpy as np
from threadpoolctl import threadpool_limits

from . import music_reference as mr
from . import teacher_qualification as tq
from .benchmark import digest, write_new
from .projector_data import read, sha

ROOT=Path('benchmarks/runs/operation-topic-v1')
DATA=Path('benchmarks/challenges/operation-topic-v1.json')
BRIEF=Path('benchmarks/OPERATION_TOPIC_V1_BRIEF.md')
FREEZE=Path('benchmarks/models/operation-topic-v1-freeze.json')
SPEC={'teacher_fold':1,'queries':36,'references':6,'pairs':216,'original_control_pairs':45,
      'design':'2speechforms×3wording/numericframes×2jointcontextconditions×3operations',
      'score':'same fixed teacher, raw pair text, mean both directional logits',
      'class_score':'mean of the two fixed reference scores per class; equal counts',
      'tie':'first in frozen class_order',
      'cutoff':'parent fold1 cutoff used per PAIR only; no class-mean acceptance gate',
      'replay_tolerance':1e-4,'batch':32,'forward_budget_seconds':120,
      'repeated_confusion':'at least2distinct wording/numeric frames exhibit the named confusion; descriptive only',
      'named_confusions':['information_to_creation','music_to_timer_remaining','creation_to_information'],
      'matched_context':'18plain/context pairs, identical body/label/references; prefix adds two cues and length jointly',
      'no_training':True,'no_threshold_change':True,'no_promotion':True,'no_final_access':True,
      'scope':'Authored, templated synthetic stress audit; no natural-user accuracy, qualification or causal-mechanism claim'}


def code_hash():
    return digest({n:sha(Path(__file__).parent/n) for n in ['operation_topic.py','music_reference.py','teacher_qualification.py','pair_probe.py','benchmark.py','projector_data.py','adequacy_data.py']})


def validate_data(d):
    classes=d['class_order']
    if classes!=['music_duration','timer_remaining','timer_create'] or len(d['queries'])!=36 or len(d['references'])!=6:
        raise ValueError('Authored cohort differs')
    items=d['queries']+d['references']
    if len({x['id'] for x in items})!=42 or len({x['text'] for x in items})!=42 or any(x['target'] not in classes or not x['text'].strip() for x in items):
        raise ValueError('Duplicate/invalid authored items')
    if Counter(x['target'] for x in d['queries'])!=Counter({c:12 for c in classes}) or Counter(x['target'] for x in d['references'])!=Counter({c:2 for c in classes}):
        raise ValueError('Class balance differs')
    factorial=Counter((q['speech_form'],q['frame'],q['distractor_context'],q['target']) for q in d['queries'])
    expected={(f,n,b,c) for f in ['question','imperative'] for n in range(3) for b in [False,True] for c in classes}
    if set(factorial)!=expected or any(v!=1 for v in factorial.values()): raise ValueError('Factorial coverage differs')
    groups={q['matched_context_group'] for q in d['queries']}
    if len(groups)!=18: raise ValueError('Matched coverage differs')
    for g in groups:
        rows=sorted([q for q in d['queries'] if q['matched_context_group']==g],key=lambda q:q['distractor_context'])
        if len(rows)!=2 or rows[0]['target']!=rows[1]['target'] or rows[0]['family']==rows[1]['family']: raise ValueError('Matched labels differ')
        plain=rows[0]['text'];context=rows[1]['text'];background,body=plain.split('. ',1)
        if context!=background+'. While music is playing and my timer is running, '+body[0].lower()+body[1:]:
            raise ValueError('Context contrast is not fixed-prefix-only')


def review_alignment(d):
    packet=read(ROOT/'blind-labels.json'); mapping=read(ROOT/'blind-mapping.json'); review=read(ROOT/'label-review.json')
    if len(packet)!=42 or len(mapping)!=42 or len(review['judgments'])!=42 or review['packet_sha256']!=digest(packet): raise ValueError('Review coverage/binding differs')
    items={x['id']:x for x in d['queries']+d['references']};byopaque={x['opaque_id']:x for x in mapping}
    if len(byopaque)!=42 or {x['id'] for x in mapping}!=set(items) or {x['opaque_id'] for x in review['judgments']}!=set(byopaque): raise ValueError('Review mapping differs')
    if len({x['opaque_id'] for x in packet})!=42 or {x['opaque_id'] for x in packet}!=set(byopaque): raise ValueError('Blind packet ID coverage differs')
    if read(ROOT/'contract.json')!=d['contract']: raise ValueError('Reviewed contract differs')
    for x in packet:
        if set(x)!= {'opaque_id','text'} or x['text']!=items[byopaque[x['opaque_id']]['id']]['text']: raise ValueError('Blind packet differs from authored text')
    disagreements=[]
    for j in review['judgments']:
        if j['label'] not in d['class_order']+['unclear'] or j['confidence'] not in ['low','medium','high'] or not isinstance(j['reason'],str) or not j['reason'].strip(): raise ValueError('Review schema differs')
        item=items[byopaque[j['opaque_id']]['id']]
        if j['label']!=item['target']: disagreements.append(item['id'])
    return {'packet_sha256':digest(packet),'mapping_sha256':digest(mapping),'judgments_sha256':sha(ROOT/'label-review.json'),'contract_sha256':sha(ROOT/'contract.json'),
            'reviewer':'/root/operation_label_review','fork_turns':'none','reviewed_n':42,'disagreements':disagreements,
            'human_validated':False,'scope':'One fresh contract-aware AI label/ambiguity review; intended labels/model outcomes hidden'}


def source(d):
    _,rr,grid=mr.check()
    summary=read(mr.ROOT/'summary.json')
    if summary['arrays_sha256']!=sha(mr.ROOT/'scores.npz'): raise ValueError('Parent diagnostic arrays differ')
    pairs=[{'a':q['text'],'b':r['text'],'query_id':q['id'],'reference_id':r['id']} for q in d['queries'] for r in d['references']]
    controls=[]
    for c in grid['original_cells']:
        a=rr[grid['queries'][c['row']]];b=rr[grid['references'][c['column']]]
        controls.append({'a':a['text'],'b':b['text'],'parent_pair_index':c['parent_pair_index']})
    if len(controls)!=45: raise ValueError('Control coverage differs')
    return pairs,controls,{'music_freeze_sha256':digest(read(mr.FREEZE)),'music_summary_sha256':digest(summary),
        'weights_sha256':sha(tq.ROOT/'fold1-weights.safetensors'),'teacher_parent_scores_sha256':sha(tq.ROOT/'test-scores.npz'),
        'threshold':grid['threshold']}


def tokenize(pairs):
    from transformers import AutoTokenizer
    tokenizer=AutoTokenizer.from_pretrained(tq.SNAPSHOT,local_files_only=True)
    a=[p['a'] for p in pairs];b=[p['b'] for p in pairs]
    lengths=[len(x) for x in tokenizer(a+b,b+a,truncation=False)['input_ids']]
    if max(lengths)>128: raise ValueError('Pair exceeds frozen input budget; no truncation repair')
    values=tokenizer(a+b,b+a,padding=True,truncation='longest_first',max_length=128,return_tensors='np')
    return {k:v.astype(np.int64) for k,v in values.items()},{'pairs':len(pairs),'maximum_full_tokens':max(lengths),'truncated':0}


def freeze():
    if FREEZE.exists() or (ROOT/'tokens.npz').exists(): raise FileExistsError('Audit already frozen')
    d=read(DATA);validate_data(d)
    if d!=read(ROOT/'draft-v1.json') or d['contract']!=read(ROOT/'contract.json'): raise ValueError('Draft/contract revision was not declared')
    review=review_alignment(d)
    if review['disagreements']:
        write_new(ROOT/'label-review-blocked.json',review);raise ValueError('Prescore label disagreement; no inference')
    pairs,controls,binding=source(d);tokens,audit=tokenize(pairs+controls)
    np.savez_compressed(ROOT/'tokens.npz',**tokens)
    write_new(ROOT/'plan.json',{'pairs':pairs,'controls':controls})
    write_new(ROOT/'review-sealed.json',review)
    write_new(FREEZE,{'spec':SPEC,'source':binding,'data_sha256':sha(DATA),'draft_sha256':sha(ROOT/'draft-v1.json'),
        'plan_sha256':digest({'pairs':pairs,'controls':controls}),'review':review,'tokens_sha256':sha(ROOT/'tokens.npz'),
        'token_audit':audit,'code_sha256':code_hash(),'brief_sha256':sha(BRIEF),
        'packages':{n:importlib.metadata.version(n) for n in ['numpy','torch','transformers']}})


def check():
    f=read(FREEZE);d=read(DATA);validate_data(d);pairs,controls,binding=source(d)
    if f['spec']!=SPEC or f['source']!=binding or f['data_sha256']!=sha(DATA) or f['draft_sha256']!=sha(ROOT/'draft-v1.json') or d!=read(ROOT/'draft-v1.json'):
        raise ValueError('Audit source/data freeze differs')
    if d['contract']!=read(ROOT/'contract.json'): raise ValueError('Review contract changed')
    if f['code_sha256']!=code_hash() or f['brief_sha256']!=sha(BRIEF) or f['review']!=review_alignment(d) or read(ROOT/'review-sealed.json')!=f['review']: raise ValueError('Code/brief/review differs')
    plan={'pairs':pairs,'controls':controls}
    if read(ROOT/'plan.json')!=plan or f['plan_sha256']!=digest(plan) or f['tokens_sha256']!=sha(ROOT/'tokens.npz'): raise ValueError('Plan/token binding differs')
    expected,audit=tokenize(pairs+controls)
    with np.load(ROOT/'tokens.npz',allow_pickle=False) as z:
        if set(z.files)!=set(expected) or audit!=f['token_audit'] or any(z[k].dtype!=np.int64 or z[k].shape!=v.shape or not np.array_equal(z[k],v) for k,v in expected.items()): raise ValueError('Source token replay differs')
    if f['packages']!={n:importlib.metadata.version(n) for n in f['packages']}: raise ValueError('Packages differ')
    return f,d,plan


def summarize(d,means,orders,threshold):
    if means.shape!=(36,6) or orders.shape!=(2,36,6) or not np.isfinite(means).all() or not np.isfinite(orders).all() or not np.array_equal(means,orders.mean(axis=0)):
        raise ValueError('Invalid score dimensions/averaging')
    classes=d['class_order'];refs=d['references'];rows=[];confusion={c:{p:0 for p in classes} for c in classes}
    class_scores=np.column_stack([means[:,[j for j,r in enumerate(refs) if r['target']==c]].mean(axis=1) for c in classes])
    for i,q in enumerate(d['queries']):
        gold=classes.index(q['target']);pred=int(class_scores[i].argmax());confusion[q['target']][classes[pred]]+=1
        same=np.asarray([r['target']==q['target'] for r in refs]);v=means[i]
        rows.append({k:q[k] for k in ['id','target','family','matched_context_group','speech_form','frame','distractor_context','background_minutes']}|
            {'predicted':classes[pred],'correct':gold==pred,'class_scores':dict(zip(classes,map(float,class_scores[i]))),
             'target_margin':float(class_scores[i,gold]-np.delete(class_scores[i],gold).max()),
             'same_class_pairs_accepted':int((v[same]>=threshold).sum()),'different_class_pairs_accepted':int((v[~same]>=threshold).sum()),
             'directional_absolute_gap_median':float(np.median(np.abs(orders[0,i]-orders[1,i]))),
             'directional_pair_cutoff_disagreements':int(((orders[0,i]>=threshold)!=(orders[1,i]>=threshold)).sum())})
    byid={r['id']:r for r in rows};matched=[]
    for group in sorted({r['matched_context_group'] for r in rows}):
        plain,context=sorted([r for r in rows if r['matched_context_group']==group],key=lambda r:r['distractor_context'])
        matched.append({'group':group,'plain_id':plain['id'],'context_id':context['id'],
                        'plain_prediction':plain['predicted'],'context_prediction':context['predicted'],
                        'prediction_changed':plain['predicted']!=context['predicted'],
                        'plain_correct':plain['correct'],'context_correct':context['correct'],
                        'target_margin_difference':context['target_margin']-plain['target_margin']})
    family={g:{'correct':sum(r['correct'] for r in rows if r['family']==g),'n':3} for g in sorted({r['family'] for r in rows})}
    factor_counts={name:{str(value):{'correct':sum(r['correct'] for r in rows if r[name]==value),'n':sum(r[name]==value for r in rows)}
                    for value in sorted({r[name] for r in rows})} for name in ['speech_form','frame','distractor_context']}
    named={
        'information_to_creation':[r for r in rows if r['target']!='timer_create' and r['predicted']=='timer_create'],
        'music_to_timer_remaining':[r for r in rows if r['target']=='music_duration' and r['predicted']=='timer_remaining'],
        'creation_to_information':[r for r in rows if r['target']=='timer_create' and r['predicted']!='timer_create']}
    named={k:{'ids':[r['id'] for r in v],'frames':sorted({r['frame'] for r in v}),'repeated_across_at_least_two_frames':len({r['frame'] for r in v})>=2} for k,v in named.items()}
    return {'queries':rows,'confusion':confusion,'correct':sum(r['correct'] for r in rows),'n':36,
        'same_class_pairs_accepted':sum(r['same_class_pairs_accepted'] for r in rows),'same_class_pairs_n':72,
        'different_class_pairs_accepted':sum(r['different_class_pairs_accepted'] for r in rows),'different_class_pairs_n':144,
        'families':family,'factor_counts':factor_counts,'matched_context':matched,
        'matched_context_prediction_changes':sum(r['prediction_changed'] for r in matched),'named_confusions':named,
        'no_population_accuracy_claim':True,'no_classmean_cutoff_gate':True,'no_requalification':True}


def evaluate():
    import torch
    from safetensors.torch import load_file
    f,d,plan=check()
    if any((ROOT/n).exists() for n in ['scores.npz','summary.json','evaluation-failed.json']): raise FileExistsError('Audit already evaluated/failed')
    if not torch.backends.mps.is_available(): raise RuntimeError('Frozen MPS unavailable')
    model=tq.load_teacher();model.load_state_dict(load_file(tq.ROOT/'fold1-weights.safetensors'),strict=True);model.eval()
    n=len(plan['pairs'])+len(plan['controls']);out=[];seconds=0.
    with np.load(ROOT/'tokens.npz',allow_pickle=False) as z,torch.inference_mode():
        tokens={k:z[k] for k in z.files}
        for start in range(0,2*n,32):
            if seconds>=120: raise RuntimeError('Inference budget exhausted')
            torch.mps.synchronize();tick=time.perf_counter()
            value=model(**tq.token_batch(tokens,list(range(start,min(start+32,2*n))))).logits[:,0].detach().cpu().numpy()
            torch.mps.synchronize();seconds+=time.perf_counter()-tick
            if seconds>120: raise RuntimeError('Inference budget exhausted')
            out.append(value)
    orders=np.concatenate(out).astype(np.float64).reshape(2,n);means=orders.mean(axis=0)
    if not np.isfinite(orders).all(): raise ValueError('Nonfinite inference')
    errors=[]
    with np.load(tq.ROOT/'test-scores.npz',allow_pickle=False) as z:
        oldmeans=z['1_teacher'];oldorders=z['1_orders'].reshape(2,-1)
        for i,c in enumerate(plan['controls']):
            j=c['parent_pair_index'];k=216+i;errors.extend([abs(float(means[k]-oldmeans[j])),*np.abs(orders[:,k]-oldorders[:,j]).tolist()])
    np.savez_compressed(ROOT/'scores.npz',means=means,orders=orders)
    if max(errors)>1e-4: raise ValueError('Original45control replay exceeds fixed tolerance')
    summary=summarize(d,means[:216].reshape(36,6),orders[:,:216].reshape(2,36,6),f['source']['threshold'])
    write_new(ROOT/'summary.json',{'freeze_sha256':digest(f),'arrays_sha256':sha(ROOT/'scores.npz'),
        'original_controls_replayed':45,'maximum_control_error':max(errors),'forward_seconds':seconds,
        'review':f['review'],**summary,'scope':SPEC['scope'],'no_training':True,'no_final_access':True,'no_promotion':True})


if __name__=='__main__':
    parser=argparse.ArgumentParser();parser.add_argument('stage',choices=['freeze','evaluate']);args=parser.parse_args()
    with threadpool_limits(limits=1):
        try:{'freeze':freeze,'evaluate':evaluate}[args.stage]()
        except Exception as error:
            if args.stage=='evaluate' and not (ROOT/'evaluation-failed.json').exists():
                write_new(ROOT/'evaluation-failed.json',{'error_type':type(error).__name__,'error':str(error),'no_retry':True})
            raise
