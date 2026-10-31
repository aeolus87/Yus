"""Frozen development-only measurement audit; no trained or deployed gate."""
import argparse
import importlib.metadata
import json
import math
import resource
import time
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np
from sklearn.metrics import roc_auc_score
from threadpoolctl import threadpool_limits

from .benchmark import digest, write_new
from .layer_support import ROOT as PREVIOUS, check as previous_check, rows, key
from .projector_data import read, sha

ROOT = Path('benchmarks/runs/support-audit-v1')
FREEZE = Path('benchmarks/models/support-audit-v1-freeze.json')
CONTRACT = Path('benchmarks/support-audit-v1-capabilities.json')
BRIEF = Path('benchmarks/SUPPORT_AUDIT_V1_BRIEF.md')
SPEC = {'encoder': 'original', 'layer': 6, 'unknown_per_intent': 10, 'known_errors': 20, 'known_correct': 20,
        'sample_salt': 'yus-support-audit-v1|sample|', 'opaque_salt': 'yus-support-audit-v1|opaque|',
        'order_salt': 'yus-support-audit-v1|order|', 'epsilon': 1e-12, 'neighbor_tie': 'first fitting row',
        'retention_grid': [.5,.7,.8,.9,.95,.99], 'oracle_useful_allowance': .005, 'oracle_macro_ood_max': .10,
        'review_escalation_count': 10, 'ratio_macro_auc_gain_screen': .05, 'cpu_seconds': 3600,
        'review_categories': ['supported','unsupported','ambiguous','context_missing'],
        'no_encoder_forward': True, 'no_training': True, 'no_gate_change': True, 'no_final_access': True}


def source():
    previous_freeze=previous_check()
    p = PREVIOUS/'original'; summary = read(PREVIOUS/'summary.json'); result = read(p/'development-result.json')
    seal = read(PREVIOUS/'head-calibration-sealed.json'); head = next(r for r in seal['records'] if r['job_id']=='original')
    fs = read(PREVIOUS/'features-sealed.json'); features = read(p/'features.json')
    if any(r['freeze_sha256']!=digest(previous_freeze) for r in [summary,seal,fs]) or seal['features_seal_sha256']!=digest(fs) or summary['head_calibration_seal_sha256']!=digest(seal):raise ValueError('Parent source seal chain differs')
    if digest(result) != summary['jobs']['original']['result_sha256'] or result['head_record_sha256'] != digest(head): raise ValueError('Original result/head differs')
    if read(p/'head-calibration.json') != head or digest(features) != head['features_record_sha256'] or digest(features) != next(r['features_record_sha256'] for r in fs['records'] if r['job_id']=='original'): raise ValueError('Feature seal differs')
    files = {name: str(p/(name+'.npz')) for name in ['fit','calibration','development_id','development_ood','calibration-scores','development-scores']}
    for name in ['fit','calibration','development_id','development_ood']:
        if sha(files[name]) != features['parts'][name]['features_sha256'] or digest(rows(name)) != features['parts'][name]['rows_sha256']: raise ValueError('Source arrays/rows differ')
    if sha(files['calibration-scores']) != head['calibration_scores_sha256'] or sha(files['development-scores']) != result['scores_sha256']: raise ValueError('Scores differ')
    return {'files': files, 'file_sha256': {k:sha(v) for k,v in files.items()}, 'head_record': head,
            'result_sha256': digest(result), 'previous_summary_sha256': digest(summary),
            'rows_sha256': {n:digest(rows(n)) for n in ['fit','calibration','development_id','development_ood']},
            'manifest_sha256': digest(read(PREVIOUS/'manifest.json')),
            'pooling_metadata_sha256': sha('research/pooling-input-metadata-v1.json')}


def freeze():
    start=time.process_time();s = source()
    if sorted(read(CONTRACT)['capabilities']) != s['head_record']['head']['classes']: raise ValueError('Capability inventory differs')
    write_new(FREEZE, {'spec':SPEC,'source':s,'contract_sha256':sha(CONTRACT),'brief_sha256':sha(BRIEF),
                      'code_sha256':sha(__file__),'packages':{n:importlib.metadata.version(n) for n in ['numpy','scikit-learn']},'cpu_seconds':time.process_time()-start})


def check():
    f = read(FREEZE)
    if f['spec']!=SPEC or f['source']!=source() or f['contract_sha256']!=sha(CONTRACT) or f['brief_sha256']!=sha(BRIEF) or f['code_sha256']!=sha(__file__): raise ValueError('Audit freeze differs')
    if f['packages']!={n:importlib.metadata.version(n) for n in f['packages']}: raise ValueError('Packages differ')
    return f


def original():
    f = check(); p = PREVIOUS/'original'; ir, oo = rows('development_id'), rows('development_ood'); rr = ir+oo
    with np.load(p/'development-scores.npz',allow_pickle=False) as v: z=v['logits'].copy(); score=v['6_scores'].copy(); accepted=v['6_accepted'].copy()
    result=read(p/'development-result.json'); classes=f['source']['head_record']['head']['classes']; pred=z.argmax(axis=1)
    if len(result['predictions'])!=len(rr) or len(score)!=len(rr): raise ValueError('Coverage differs')
    for row, pr, k, yes in zip(rr,result['predictions'],pred,accepted):
        if pr['id']!=row['id'] or pr['text_sha256']!=digest(row['text']) or pr['gold']!=row['category'] or pr['choice']!=classes[int(k)] or pr['6_accepted']!=bool(yes): raise ValueError('Prediction binding differs')
    if not np.array_equal(accepted,score>=f['source']['head_record']['thresholds']['6']): raise ValueError('Original cutoff differs')
    return f,rr,pred,score,accepted


def prepare():
    start=time.process_time();f,rr,pred,_,_=original();n=len(rows('development_id'));classes=f['source']['head_record']['head']['classes']
    good=np.asarray([classes[int(k)]==r['category'] for r,k in zip(rr[:n],pred[:n])]); selected=[]
    for label in sorted({r['category'] for r in rr[n:]}):
        ix=sorted([i for i in range(n,len(rr)) if rr[i]['category']==label],key=lambda i:key(rr[i]['id'],SPEC['sample_salt']))
        if len(ix)<10: raise ValueError('Unknown sample undersized')
        selected.extend((i,'unknown') for i in ix[:10])
    for correct,category in [(False,'known_error'),(True,'known_correct')]:
        ix=sorted(np.flatnonzero(good==correct),key=lambda i:key(rr[i]['id'],SPEC['sample_salt']))
        if len(ix)<20: raise ValueError('Known sample undersized')
        selected.extend((int(i),category) for i in ix[:20])
    cases=[{'opaque_id':key(rr[i]['id'],SPEC['opaque_salt'])[:20],'text':rr[i]['text']} for i,_ in selected]
    mapping=[{'opaque_id':key(rr[i]['id'],SPEC['opaque_salt'])[:20],'index':i,'stratum':s,'source_id':rr[i]['id'],'gold':rr[i]['category'],'text_sha256':digest(rr[i]['text'])} for i,s in selected]
    cases.sort(key=lambda c:key(c['opaque_id'],SPEC['order_salt'])); mapping.sort(key=lambda c:key(c['opaque_id'],SPEC['order_salt']))
    if len(cases)!=140 or len({c['opaque_id'] for c in cases})!=140: raise ValueError('Sample coverage differs')
    ROOT.mkdir(parents=True,exist_ok=False)
    write_new(ROOT/'blind-cases.json',{'cases':cases}); write_new(ROOT/'sample-mapping.json',mapping)
    write_new(ROOT/'sample-sealed.json',{'freeze_sha256':digest(f),'blind_sha256':sha(ROOT/'blind-cases.json'),'mapping_sha256':sha(ROOT/'sample-mapping.json'),
                                       'n':140,'counts':dict(Counter(r['stratum'] for r in mapping)),'cpu_seconds':time.process_time()-start})


def metric(score,threshold,good,oodlabels,groups):
    n=len(good);accepted=score>=threshold;by={c:float(accepted[n:][np.asarray(oodlabels)==c].mean()) for c in sorted(set(oodlabels))}
    return {'threshold':float(threshold) if np.isfinite(threshold) else str(threshold),
            'id_retention':float(accepted[:n].mean()),'useful':float((good&accepted[:n]).mean()),
            'accepted_wrong':float(((~good)&accepted[:n]).mean()),
            'conditional_id_error':float(((~good)&accepted[:n]).sum()/accepted[:n].sum()) if accepted[:n].any() else None,
            'ood_micro':float(accepted[n:].mean()),'ood_macro':float(np.mean(list(by.values()))),
            'ood_by_intent':by,'ood_by_group_macro':{str(i):float(np.mean([by[c] for c in group])) for i,group in enumerate(groups)}}


def frontier(score,good,oodlabels,floor,ceiling):
    """Whole tied groups, including none/all, under >=; no interpolation."""
    n=len(good);labels=sorted(set(oodlabels));counts=Counter(oodlabels)
    correct=np.r_[good.astype(float),np.zeros(len(oodlabels))]/n
    unknown=np.r_[np.zeros(n),[1/(len(labels)*counts[c]) for c in oodlabels]]
    order=np.argsort(-score,kind='stable');end=np.r_[np.flatnonzero(np.diff(score[order])!=0),len(score)-1]
    thresholds=np.r_[np.inf,score[order][end]];useful=np.r_[0,np.cumsum(correct[order])[end]];ood=np.r_[0,np.cumsum(unknown[order])[end]]
    valid=useful>=floor-1e-12;ix=np.flatnonzero(valid)
    best=int(ix[np.argmin(ood[ix])]) if len(ix) else None
    return {'threshold':thresholds,'useful':useful,'ood_macro':ood}, {
        'useful_floor':float(floor),'macro_ood_ceiling':ceiling,'feasible':bool(np.any(valid&(ood<=ceiling+1e-12))),
        'minimum_macro_ood_at_useful_floor':float(ood[best]) if best is not None else None,
        'maximum_useful_at_macro_ood_ceiling':float(useful[ood<=ceiling+1e-12].max()),
        'oracle_threshold':float(thresholds[best]) if best is not None and np.isfinite(thresholds[best]) else None,
        'whole_tied_groups':True,'scope':'Retrospective development feasibility only; no cutoff deployed'}


def numeric():
    start=time.process_time();f,rr,pred,cosine,accepted=original();n=len(rows('development_id'));fitrows=rows('fit');classes=f['source']['head_record']['head']['classes']
    p=PREVIOUS/'original';cache={}
    for name in ['fit','development_id','development_ood']:
        with np.load(p/(name+'.npz'),allow_pickle=False) as v:cache[name]=v['6'].copy()
    raw=np.concatenate([cache['development_id'],cache['development_ood']]);head=f['source']['head_record']['head']
    logits=raw@np.asarray(head['coefficients']).T+np.asarray(head['intercept'])
    with np.load(p/'development-scores.npz',allow_pickle=False) as v:
        if not np.allclose(logits,v['logits'],rtol=0,atol=1e-4) or not np.array_equal(logits.argmax(axis=1),pred):raise ValueError('Classifier replay differs')
    refs=cache['fit']/np.linalg.norm(cache['fit'],axis=1,keepdims=True);query=raw/np.linalg.norm(raw,axis=1,keepdims=True)
    if not np.isfinite(refs).all() or not np.isfinite(query).all():raise ValueError('Invalid normalized features')
    sim=np.concatenate([query[i:i+64]@refs.T for i in range(0,len(query),64)])
    if not np.isfinite(sim).all() or sim.max()>1+1e-5 or sim.min() < -1-1e-5:raise ValueError('Invalid cosine')
    replay=sim.max(axis=1)
    if not np.allclose(replay,cosine,rtol=0,atol=1e-5):raise ValueError('Cosine replay differs')
    fy=np.asarray([classes.index(r['category']) for r in fitrows]);same=fy[None,:]==pred[:,None]
    nearest=sim.argmax(axis=1);ni=np.where(same,sim,-np.inf).argmax(axis=1);oi=np.where(~same,sim,-np.inf).argmax(axis=1)
    ds=np.sqrt(np.maximum(0,2-2*sim[np.arange(len(rr)),ni]));do=np.sqrt(np.maximum(0,2-2*sim[np.arange(len(rr)),oi]));ratio=do/np.maximum(ds,1e-12)
    good=np.asarray([classes[int(k)]==r['category'] for r,k in zip(rr[:n],pred[:n])]);labels=[r['category'] for r in rr[n:]]
    groups=read(PREVIOUS/'manifest.json')['development_unknown_groups'];auc={};summaries={}
    scores={'cosine':cosine,'negative_predicted_class_distance':-ds,'unfiltered_ratio':ratio}
    for name,s in scores.items():
        by={c:float(roc_auc_score(np.r_[np.ones(n),np.zeros(sum(x==c for x in labels))],np.r_[s[:n],s[n:][np.asarray(labels)==c]])) for c in sorted(set(labels))}
        auc[name]={'support_micro':float(roc_auc_score(np.r_[np.ones(n),np.zeros(len(labels))],s)),
                   'support_macro_intent':float(np.mean(list(by.values()))),'by_unknown_intent':by,
                   'by_unknown_group_macro':{str(i):float(np.mean([by[c] for c in g])) for i,g in enumerate(groups)},
                   'known_correct_vs_wrong':float(roc_auc_score(good,s[:n])),
                   'correct_known_vs_unknown':float(roc_auc_score(np.r_[np.ones(good.sum()),np.zeros(len(labels))],np.r_[s[:n][good],s[n:]]))}
    for name,ix in [('correct_supported',np.flatnonzero(good)),('wrong_supported',np.flatnonzero(~good)),('unknown',np.arange(n,len(rr)))]:
        summaries[name]={'n':len(ix),'neighbor_classifier_agreement':float((fy[nearest[ix]]==pred[ix]).mean()),
                        'quantiles_min_q25_median_q75_max':{k:np.quantile(v[ix],[0,.25,.5,.75,1]).tolist() for k,v in {**scores,'distance_same':ds,'distance_other':do}.items()}}
    with np.load(p/'calibration-scores.npz',allow_pickle=False) as v:cal=v['6'].copy()
    grid=[]
    for retention in SPEC['retention_grid']:
        threshold=float(np.quantile(cal,1-retention,method='lower'));m=metric(cosine,threshold,good,labels,groups)
        grid.append({'requested_calibration_retention':retention,'actual_calibration_retention':float((cal>=threshold).mean()),**m})
    baseline=metric(cosine,f['source']['head_record']['thresholds']['6'],good,labels,groups)
    curve,oracle=frontier(cosine,good,labels,baseline['useful']-.005,.10)
    pack=ROOT/'numeric.npz';np.savez_compressed(pack,cosine=cosine,distance_same=ds,distance_other=do,ratio=ratio,
        nearest=nearest,nearest_same=ni,nearest_other=oi,choices=pred,**{'frontier_'+k:v for k,v in curve.items()})
    reuse=Counter(nearest[n:].tolist());hubs=reuse.most_common(10)
    ratio_gain=auc['unfiltered_ratio']['support_macro_intent']-auc['cosine']['support_macro_intent']
    group_gains={g:auc['unfiltered_ratio']['by_unknown_group_macro'][g]-auc['cosine']['by_unknown_group_macro'][g] for g in ['0','1','2']}
    records=[{'id':r['id'],'text_sha256':digest(r['text']),'gold':r['category'],'choice':classes[int(pred[i])],
              'cosine':float(cosine[i]),'distance_same':float(ds[i]),'distance_other':float(do[i]),'ratio':float(ratio[i]),
              'nearest_reference_id':fitrows[int(nearest[i])]['id'],'nearest_same_id':fitrows[int(ni[i])]['id'],'nearest_other_id':fitrows[int(oi[i])]['id']} for i,r in enumerate(rr)]
    write_new(ROOT/'measurements.json',records)
    write_new(ROOT/'numeric-summary.json',{'freeze_sha256':digest(f),'numeric_sha256':sha(pack),'measurements_sha256':digest(records),
        'cosine_replay_max_error':float(np.abs(replay-cosine).max()),'auc':auc,'strata':summaries,'original_point':baseline,'calibrated_grid':grid,'oracle':oracle,
        'reference_counts':dict(Counter(r['category'] for r in fitrows)),
        'unknown_neighbor_reuse':{'distinct_reference_n':len(reuse),'top10_fraction':sum(c for _,c in hubs)/len(labels),
            'top10':[{'reference_id':fitrows[i]['id'],'class':fitrows[i]['category'],'requests':c} for i,c in hubs]},
        'zero_same_distances':int((ds==0).sum()),'ratio_evidence_screen':{'macro_auc_gain':ratio_gain,'group_gains':group_gains,
            'passes':bool(ratio_gain>=.05 and all(v>0 for v in group_gains.values())),'not_a_detector_result':True},
        'cpu_seconds':time.process_time()-start,'no_promotion':True,'no_final_access':True})


def seal_reviews():
    start=time.process_time();f=check();sample=read(ROOT/'sample-sealed.json')
    if sample['freeze_sha256']!=digest(f) or sample['blind_sha256']!=sha(ROOT/'blind-cases.json') or sample['mapping_sha256']!=sha(ROOT/'sample-mapping.json'):raise ValueError('Sample differs')
    if not all((ROOT/('review-'+r+'-phase1.json')).exists() for r in ['a','b']):raise ValueError('Both phase1 reviews must finish before either is read')
    expected={r['opaque_id'] for r in read(ROOT/'blind-cases.json')['cases']};records=[]
    for reviewer in ['a','b']:
        path=ROOT/('review-'+reviewer+'-phase1.json');review=read(path)
        cases=review['judgments']
        if len(cases)!=140 or len({r['opaque_id'] for r in cases})!=140 or {r['opaque_id'] for r in cases}!=expected:raise ValueError('Review coverage differs')
        for r in cases:
            if r['category'] not in SPEC['review_categories'] or not isinstance(r['confidence'],(int,float)) or not 0<=r['confidence']<=1 or not isinstance(r['rationale'],str) or not isinstance(r['requested_action'],str) or not isinstance(r['supported_labels'],list) or not set(r['supported_labels'])<=set(read(CONTRACT)['capabilities']):raise ValueError('Review schema differs')
            if r['category']=='supported' and not r['supported_labels']:raise ValueError('Supported judgment needs capability label')
        records.append({'reviewer':reviewer,'sha256':sha(path)})
    write_new(ROOT/'phase1-sealed.json',{'freeze_sha256':digest(f),'sample_sha256':digest(sample),'reviews':records,'cpu_seconds':time.process_time()-start})


def reveal():
    start=time.process_time();f,rr,pred,_,accepted=original();seal=read(ROOT/'phase1-sealed.json');classes=f['source']['head_record']['head']['classes'];fitrows=rows('fit');sample=read(ROOT/'sample-sealed.json')
    if seal['freeze_sha256']!=digest(f) or seal['sample_sha256']!=digest(sample) or sample['blind_sha256']!=sha(ROOT/'blind-cases.json') or sample['mapping_sha256']!=sha(ROOT/'sample-mapping.json'):raise ValueError('Phase1/sample seal differs')
    for record in seal['reviews']:
        if sha(ROOT/('review-'+record['reviewer']+'-phase1.json'))!=record['sha256']:raise ValueError('Locked review changed')
    summary=read(ROOT/'numeric-summary.json');path=ROOT/'numeric.npz'
    if summary['numeric_sha256']!=sha(path):raise ValueError('Numeric data differs')
    with np.load(path,allow_pickle=False) as v:nearest={k:v[k].copy() for k in ['nearest','nearest_same','nearest_other']}
    cases=[]
    for mapped in read(ROOT/'sample-mapping.json'):
        i=mapped['index']
        if not isinstance(i,int) or not 0<=i<len(rr) or mapped['source_id']!=rr[i]['id'] or mapped['text_sha256']!=digest(rr[i]['text']) or mapped['gold']!=rr[i]['category'] or mapped['opaque_id']!=key(rr[i]['id'],SPEC['opaque_salt'])[:20]:raise ValueError('Sample row binding differs')
        cases.append({'opaque_id':mapped['opaque_id'],'text':rr[i]['text'],'annotated_root':rr[i]['category'],
            'model_choice':classes[int(pred[i])],'original_accepted':bool(accepted[i]),
            **{k:{'text':fitrows[int(v[i])]['text'],'label':fitrows[int(v[i])]['category']} for k,v in nearest.items()}})
    write_new(ROOT/'revealed-evidence.json',{'phase1_seal_sha256':digest(seal),'cases':cases,'cpu_seconds':time.process_time()-start})


def aggregate():
    start=time.process_time();f=check();seal=read(ROOT/'phase1-sealed.json');sample=read(ROOT/'sample-sealed.json')
    if seal['freeze_sha256']!=digest(f) or seal['sample_sha256']!=digest(sample):raise ValueError('Phase1 source differs')
    if sha(ROOT/'blind-cases.json')!=sample['blind_sha256'] or sha(ROOT/'sample-mapping.json')!=sample['mapping_sha256']:raise ValueError('Sample changed')
    reviews={};phase2={};bindings={}
    for reviewer in ['a','b']:
        path=ROOT/('review-'+reviewer+'-phase1.json')
        if sha(path)!=next(r['sha256'] for r in seal['reviews'] if r['reviewer']==reviewer):raise ValueError('Locked review changed')
        reviews[reviewer]={r['opaque_id']:r for r in read(path)['judgments']}
        pp=ROOT/('review-'+reviewer+'-phase2.json');phase2[reviewer]=read(pp);bindings[reviewer]=sha(pp)
    mapping=read(ROOT/'sample-mapping.json');expected={r['opaque_id'] for r in mapping};evidence=read(ROOT/'revealed-evidence.json')
    if evidence['phase1_seal_sha256']!=digest(seal) or {r['opaque_id'] for r in evidence['cases']}!=expected:raise ValueError('Reveal coverage differs')
    for reviewer,p in phase2.items():
        if p['phase1_sha256']!=next(r['sha256'] for r in seal['reviews'] if r['reviewer']==reviewer) or p['revealed_sha256']!=sha(ROOT/'revealed-evidence.json'):raise ValueError('Phase2 bindings differ')
        cc=p['cases']
        if len(cc)!=140 or len({r['opaque_id'] for r in cc})!=140 or {r['opaque_id'] for r in cc}!=expected:raise ValueError('Phase2 coverage differs')
        allowed={'model_action_mismatch','neighbor_action_mismatch','topic_only_match','annotation_contract_disagreement','context_missing','contract_rule_conflict'}
        if any(not isinstance(r['flags'],list) or not set(r['flags'])<=allowed or not isinstance(r['note'],str) for r in cc):raise ValueError('Phase2 schema differs')
    strata={};public=[]
    for name in ['unknown','known_error','known_correct']:
        mm=[r for r in mapping if r['stratum']==name];flagged=[];disagree=[]
        for r in mm:
            aa,bb=reviews['a'][r['opaque_id']],reviews['b'][r['opaque_id']]
            if aa['category']!=bb['category']:disagree.append(r['opaque_id'])
            if aa['category']!=bb['category'] or any(x['category'] in ['ambiguous','context_missing'] for x in [aa,bb]):flagged.append(r['opaque_id'])
            public.append({'opaque_id':r['opaque_id'],'stratum':name,'annotation_root':r['gold'],
                           'a_category':aa['category'],'b_category':bb['category'],'a_confidence':aa['confidence'],'b_confidence':bb['confidence']})
        strata[name]={'n':len(mm),'reviewer_category_counts':{v:dict(Counter(reviews[v][r['opaque_id']]['category'] for r in mm)) for v in ['a','b']},
                      'disagreement_n':len(disagree),'flagged_n':len(flagged),'flagged_ids':flagged,
                      'both_supported_n':sum(all(reviews[v][r['opaque_id']]['category']=='supported' for v in ['a','b']) for r in mm),
                      'both_unsupported_n':sum(all(reviews[v][r['opaque_id']]['category']=='unsupported' for v in ['a','b']) for r in mm)}
    adjudication=read(ROOT/'contract-adjudication.json');confirmed=[]
    rules=read(CONTRACT)['capabilities']
    named_by_reviewer={}
    for reviewer in ['a','b']:
        named=defaultdict(set)
        for item in phase2[reviewer]['contract_contradictions']:
            if item['rule_id'] not in rules or not set(item['case_ids'])<=expected or not item['explanation']:raise ValueError('Invalid reviewer contradiction')
            named[item['rule_id']].update(item['case_ids'])
        named_by_reviewer[reviewer]=named
    candidates={rule for rule in rules if len(named_by_reviewer['a'][rule]&named_by_reviewer['b'][rule])>=2}
    if len(adjudication['records'])!=len(candidates) or {r['rule_id'] for r in adjudication['records']}!=candidates:raise ValueError('Adjudication must cover every shared two-case rule claim exactly once')
    for record in adjudication['records']:
        if record['rule_id'] not in rules or record['quoted_rule']!=rules[record['rule_id']] or not record['reason']:raise ValueError('Every accepted or rejected adjudication needs a valid rule quotation and reason')
        if record['confirmed']:
            rule=record['rule_id'];ids=set(record['case_ids'])
            if rule not in rules or len(ids)<2 or not ids<=expected or record['quoted_rule']!=rules[rule] or not record['reason']:raise ValueError('Invalid adjudication')
            for reviewer in ['a','b']:
                named={case for item in phase2[reviewer]['contract_contradictions'] if item['rule_id']==rule and item['explanation'] for case in item['case_ids']}
                if not ids<=named:raise ValueError('Contradiction not independently supported')
            confirmed.append(record)
    ns=read(ROOT/'numeric-summary.json')
    if ns['freeze_sha256']!=digest(f) or ns['numeric_sha256']!=sha(ROOT/'numeric.npz') or ns['measurements_sha256']!=digest(read(ROOT/'measurements.json')):raise ValueError('Numeric provenance differs')
    flags={'review_escalation':strata['unknown']['flagged_n']>=10,'systematic_contract_contradiction':bool(confirmed),
           'oracle_feasible':ns['oracle']['feasible'],'ratio_evidence_screen':ns['ratio_evidence_screen']['passes']}
    write_new(ROOT/'review-summary.json',{'freeze_sha256':digest(f),'phase1_seal_sha256':digest(seal),'phase2_sha256':bindings,
        'revealed_sha256':sha(ROOT/'revealed-evidence.json'),'adjudication_sha256':sha(ROOT/'contract-adjudication.json'),
        'strata':strata,'confirmed_contract_contradictions':confirmed,'flags':flags,'opaque_judgments':public,
        'phase2_flag_counts':{reviewer:dict(Counter(flag for r in p['cases'] for flag in r['flags'])) for reviewer,p in phase2.items()},
        'scope':'Two AI reviews, provisional; balanced unknown sample and error-enriched known strata, not human ground truth or population ambiguity estimates',
        'cpu_seconds':time.process_time()-start,'no_relabeling':True,'no_promotion':True})


if __name__=='__main__':
    parser=argparse.ArgumentParser();parser.add_argument('stage',choices=['freeze','prepare','numeric','seal_reviews','reveal','aggregate']);args=parser.parse_args()
    prior=sum(read(ROOT/name)['cpu_seconds'] for name in ['sample-sealed.json','numeric-summary.json','phase1-sealed.json','revealed-evidence.json','review-summary.json'] if (ROOT/name).exists())
    if FREEZE.exists():prior+=read(FREEZE)['cpu_seconds']
    remaining=math.floor(3600-prior)
    if remaining<=0:raise RuntimeError('Audit CPU budget exhausted')
    resource.setrlimit(resource.RLIMIT_CPU,(remaining,remaining))
    with threadpool_limits(limits=1):{'freeze':freeze,'prepare':prepare,'numeric':numeric,'seal_reviews':seal_reviews,'reveal':reveal,'aggregate':aggregate}[args.stage]()
