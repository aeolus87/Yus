"""One retrospective ratio-gate follow-up, retaining unresolved source semantics."""
import argparse
import hashlib
import importlib.metadata
import json
import math
import re
import resource
import time
import zipfile
from pathlib import Path

import numpy as np
from threadpoolctl import threadpool_limits

from .benchmark import digest, write_new
from .adequacy_data import canonical
from .layer_support import ROOT as FEATURES, ARCHIVE_SHA, rows, bootstrap
from .projector_data import read, sha
from .support_audit import ROOT as AUDIT, check as audit_check, original, frontier, metric

ROOT=Path('benchmarks/runs/relative-support-v1')
FREEZE=Path('benchmarks/models/relative-support-v1-freeze.json')
BRIEF=Path('benchmarks/RELATIVE_SUPPORT_V1_BRIEF.md')
CLARIFICATION=Path('benchmarks/relative-support-v1-source-clarification.json')
SPEC={'encoder':'original','block':6,'epsilon':1e-12,'ratio':'d_other/max(d_same,epsilon)',
      'dtype':'float32 features, normalization, cosine, distances and ratio; original raw-head arithmetic',
      'tie':'first fitting-row index','calibration_quantile':.05,'quantile_method':'lower','accept':'>=',
      'useful_allowance':.005,'macro_ood_ceiling':.10,'accepted_wrong_allowance':0.,
      'bootstrap_samples':2000,'case_seed':20261120,'intent_seed':20261121,
      'calibration_resamples':1000,'calibration_seed':20261122,'cpu_budget_seconds':3600,
      'primary':'Unchanged full corpus-root-label benchmark, 1965ID/848OOD',
      'secondary':'Fixed previous AI-review slices only; no relabeling, exclusion or rescue',
      'scope':'Retrospective opened MTOP development; unresolved semantic/context uncertainty, not validated capability routing',
      'no_encoder_forward':True,'no_training':True,'no_final_access':True,'no_promotion':True}


def clarify():
    start=time.process_time();audit_check();root=Path('benchmarks/runs/layer-support-v1-source/mtop.zip')
    if sha(root)!=ARCHIVE_SHA:raise ValueError('MTOP archive changed')
    review=read(AUDIT/'review-summary.json');mapping={r['opaque_id']:r for r in read(AUDIT/'sample-mapping.json')}
    phase1={v:{r['opaque_id']:r for r in read(AUDIT/('review-'+v+'-phase1.json'))['judgments']} for v in ['a','b']}
    flagged=review['strata']['unknown']['flagged_ids'];overlap=[r['opaque_id'] for r in review['opaque_judgments'] if r['stratum']=='unknown' and r['a_category']==r['b_category']=='supported']
    if len(flagged)!=17 or len(overlap)!=1:raise ValueError('Fixed review membership differs')
    z=zipfile.ZipFile(root);lines={s:z.read('mtop/en/'+s+'.txt').decode().splitlines() for s in ['train','eval']}
    selected={};evidence=[];public=[]
    for oid in flagged+overlap:
        mr=mapping[oid];split,index=mr['source_id'].removeprefix('mtop-en-').rsplit('-',1)
        if split not in lines:raise ValueError('Reserved split prohibited')
        v=lines[split][int(index)].split('\t');parsed=['IN:'+x for x in re.findall(r'\[IN:([^\s\]]+)',v[6])]
        if len(v)!=8 or digest(v[3])!=mr['text_sha256'] or v[1]!=mr['gold'] or not parsed or parsed[0]!=v[1]:raise ValueError('Source binding/root differs')
        selected[canonical(v[3])]=oid
        categories=[phase1[a][oid]['category'] for a in ['a','b']]
        status='authored_contract_overlap' if oid in overlap else 'review_disagreement' if categories[0]!=categories[1] else 'context_missing' if categories[0]=='context_missing' else 'ambiguous_action'
        record={'opaque_id':oid,'source_id':mr['source_id'],'text_sha256':mr['text_sha256'],'annotated_root':v[1],
                'source_row_sha256':digest(v),'source_parse_sha256':digest(v[6]),'parse_intents':sorted(set(parsed)),
                'slot_types':sorted(set(re.findall(r'\[SL:([^\s\]]+)',v[6]))),'source_binding_verified':True,
                'semantic_status':status,'semantic_certainty_resolved':False,'review_categories':categories}
        public.append(record);evidence.append({**record,'text':v[3],'parse':v[6],'domain':v[4]})
    variants={oid:[] for oid in flagged+overlap}
    for split,ll in lines.items():
        for index,line in enumerate(ll):
            v=line.split('\t');oid=selected.get(canonical(v[3]))
            if oid is not None:
                variants[oid].append({'source_id':f'mtop-en-{split}-{index:05d}','root':v[1],'row_sha256':digest(v),'parse_sha256':digest(v[6])})
    for r in public:
        r['train_eval_canonical_variants']=variants[r['opaque_id']]
        if any(v['root']!=r['annotated_root'] for v in r['train_eval_canonical_variants']):raise ValueError('Conflicting canonical root found')
    ROOT.mkdir(parents=True,exist_ok=False);write_new(ROOT/'clarification-evidence.json',evidence)
    result={'source_archive_sha256':ARCHIVE_SHA,'review_summary_sha256':digest(review),'sample_mapping_sha256':sha(AUDIT/'sample-mapping.json'),
        'records':public,'flagged_n':17,'additional_contract_overlap_n':1,'structural_binding_errors':0,
        'decision':'Source integrity verified; ambiguity/context and authored-contract/root-label mismatch remain documented. Proceed only as retrospective unchanged-root-label diagnostic.',
        'no_relabeling':True,'no_case_deletion':True,'no_human_validation':True,'no_test_rows_read':True,
        'local_evidence_sha256':sha(ROOT/'clarification-evidence.json'),'cpu_seconds':time.process_time()-start}
    write_new(CLARIFICATION,result);write_new(ROOT/'clarification.json',result)


def source():
    af=audit_check();s=read(AUDIT/'numeric-summary.json');r=read(AUDIT/'review-summary.json');c=read(CLARIFICATION)
    if s['freeze_sha256']!=digest(af) or r['freeze_sha256']!=digest(af) or sha(AUDIT/'numeric.npz')!=s['numeric_sha256']:raise ValueError('Audit provenance differs')
    if c!=read(ROOT/'clarification.json') or c['review_summary_sha256']!=digest(r) or c['local_evidence_sha256']!=sha(ROOT/'clarification-evidence.json') or c['structural_binding_errors']!=0:raise ValueError('Clarification differs')
    phase1=read(AUDIT/'phase1-sealed.json');sample=read(AUDIT/'sample-sealed.json')
    if r['phase1_seal_sha256']!=digest(phase1) or phase1['sample_sha256']!=digest(sample) or c['sample_mapping_sha256']!=sha(AUDIT/'sample-mapping.json') or sample['mapping_sha256']!=sha(AUDIT/'sample-mapping.json') or sample['blind_sha256']!=sha(AUDIT/'blind-cases.json') or r['revealed_sha256']!=sha(AUDIT/'revealed-evidence.json'):raise ValueError('Review/sample chain differs')
    for record in phase1['reviews']:
        if sha(AUDIT/('review-'+record['reviewer']+'-phase1.json'))!=record['sha256']:raise ValueError('Locked review changed')
    return {'audit_freeze_sha256':digest(af),'numeric_summary_sha256':digest(s),'review_summary_sha256':digest(r),
            'numeric_arrays_sha256':sha(AUDIT/'numeric.npz'),'clarification_sha256':digest(c),
            'original_source':af['source']}


def code_hash():
    return digest({n:sha(Path(__file__).parent/n) for n in ['relative_support.py','support_audit.py','layer_support.py','benchmark.py','adequacy_data.py','adequacy_evaluate.py']})


def freeze():
    start=time.process_time()
    write_new(FREEZE,{'spec':SPEC,'source':source(),'code_sha256':code_hash(),'brief_sha256':sha(BRIEF),
                      'packages':{n:importlib.metadata.version(n) for n in ['numpy','scikit-learn']},'cpu_seconds':time.process_time()-start})


def check():
    f=read(FREEZE)
    if f['spec']!=SPEC or f['source']!=source() or f['code_sha256']!=code_hash() or f['brief_sha256']!=sha(BRIEF):raise ValueError('Relative-support freeze differs')
    if f['packages']!={n:importlib.metadata.version(n) for n in f['packages']}:raise ValueError('Packages differ')
    return f


def ratios(query,reference,head,fitlabels):
    classes=head['classes']
    if query.ndim!=2 or reference.ndim!=2 or query.shape[1]!=reference.shape[1] or not len(query) or not len(reference) or query.dtype!=np.float32 or reference.dtype!=np.float32:raise ValueError('Invalid float32 feature shapes')
    if len(fitlabels)!=len(reference) or set(fitlabels)!=set(classes) or len(classes)!=len(set(classes)):raise ValueError('Reference/class coverage differs')
    if not np.isfinite(query).all() or not np.isfinite(reference).all() or (np.linalg.norm(query,axis=1)<=0).any() or (np.linalg.norm(reference,axis=1)<=0).any():raise ValueError('Invalid feature norms')
    coefficients=np.asarray(head['coefficients']);intercept=np.asarray(head['intercept'])
    if coefficients.shape!=(len(classes),query.shape[1]) or intercept.shape!=(len(classes),) or not np.isfinite(coefficients).all() or not np.isfinite(intercept).all():raise ValueError('Invalid head')
    prediction=(query@coefficients.T+intercept).argmax(axis=1)
    u=query/np.linalg.norm(query,axis=1,keepdims=True);ref=reference/np.linalg.norm(reference,axis=1,keepdims=True)
    if not np.isfinite(u).all() or not np.isfinite(ref).all():raise ValueError('Invalid feature norms')
    sim=np.concatenate([u[i:i+64]@ref.T for i in range(0,len(u),64)])
    if sim.max()>1+1e-5 or sim.min() < -1-1e-5:raise ValueError('Invalid cosine')
    y=np.asarray([classes.index(c) for c in fitlabels]);same=y[None,:]==prediction[:,None]
    si=np.where(same,sim,-np.inf).argmax(axis=1);oi=np.where(~same,sim,-np.inf).argmax(axis=1)
    ds=np.sqrt(np.maximum(0,2-2*sim[np.arange(len(u)),si]));do=np.sqrt(np.maximum(0,2-2*sim[np.arange(len(u)),oi]));score=do/np.maximum(ds,1e-12)
    if not np.isfinite(score).all():raise ValueError('Invalid ratio')
    return {'ratio':score,'choices':prediction,'distance_same':ds,'distance_other':do,'nearest_same':si,'nearest_other':oi}


def calibrate():
    start=time.process_time();f=check();p=FEATURES/'original';head=f['source']['original_source']['head_record']['head']
    if any((ROOT/name).exists() for name in ['calibration.npz','calibration-sealed.json','development.npz','predictions.json','summary.json']):raise FileExistsError('Calibration or evaluation artifacts already exist')
    with np.load(p/'fit.npz',allow_pickle=False) as v:xf=v['6'].copy()
    with np.load(p/'calibration.npz',allow_pickle=False) as v:xc=v['6'].copy()
    with np.load(p/'calibration-scores.npz',allow_pickle=False) as v:cosine=v['6'].copy()
    if xf.shape!=(len(rows('fit')),384) or xc.shape!=(len(rows('calibration')),384) or cosine.shape!=(len(xc),) or not np.isfinite(cosine).all() or set(r['category'] for r in rows('calibration'))!=set(head['classes']):raise ValueError('Calibration shape/coverage differs')
    if float(np.quantile(cosine,.05,method='lower'))!=f['source']['original_source']['head_record']['thresholds']['6']:raise ValueError('Original cosine calibration differs')
    result=ratios(xc,xf,head,[r['category'] for r in rows('fit')]);threshold=float(np.quantile(result['ratio'],.05,method='lower'))
    path=ROOT/'calibration.npz';np.savez_compressed(path,**result,cosine=cosine)
    write_new(ROOT/'calibration-sealed.json',{'freeze_sha256':digest(f),'arrays_sha256':sha(path),'ratio_threshold':threshold,
        'cosine_threshold':f['source']['original_source']['head_record']['thresholds']['6'],
        'ratio_accepted':int((result['ratio']>=threshold).sum()),'calibration_n':len(xc),
        'zero_same_distances':int((result['distance_same']==0).sum()),'cpu_seconds':time.process_time()-start,
        'ratio_development_frontier_opened':False,'ratio_operating_point_evaluated':False})


def evaluate():
    start=time.process_time();f=check();seal=read(ROOT/'calibration-sealed.json');path=ROOT/'calibration.npz'
    if any((ROOT/name).exists() for name in ['development.npz','predictions.json','summary.json']):raise FileExistsError('Development artifacts already exist')
    if seal['freeze_sha256']!=digest(f) or seal['arrays_sha256']!=sha(path):raise ValueError('Calibration seal differs')
    with np.load(path,allow_pickle=False) as v:cal={k:v[k].copy() for k in ['ratio','cosine']}
    if seal['calibration_n']!=len(rows('calibration')) or any(v.shape!=(seal['calibration_n'],) or not np.isfinite(v).all() for v in cal.values()) or seal['ratio_accepted']!=int((cal['ratio']>=seal['ratio_threshold']).sum()):raise ValueError('Calibration arrays/counts differ')
    if seal['ratio_threshold']!=float(np.quantile(cal['ratio'],.05,method='lower')):raise ValueError('Ratio cutoff differs')
    _,rr,pred,cosine,original_accept=original();n=len(rows('development_id'));labels=[r['category'] for r in rr[n:]];groups=read(FEATURES/'manifest.json')['development_unknown_groups'];head=f['source']['original_source']['head_record']['head']
    good=np.asarray([head['classes'][int(i)]==r['category'] for i,r in zip(pred[:n],rr[:n])])
    with np.load(AUDIT/'numeric.npz',allow_pickle=False) as v:ratio=v['ratio'].copy()
    p=FEATURES/'original'
    with np.load(p/'fit.npz',allow_pickle=False) as v:xf=v['6'].copy()
    with np.load(p/'development_id.npz',allow_pickle=False) as v:xi=v['6'].copy()
    with np.load(p/'development_ood.npz',allow_pickle=False) as v:xo=v['6'].copy()
    replay=ratios(np.concatenate([xi,xo]),xf,head,[r['category'] for r in rows('fit')])
    if not np.array_equal(replay['choices'],pred) or not np.allclose(replay['ratio'],ratio,rtol=0,atol=1e-6):raise ValueError('Recorded ratio replay differs')
    thresholds={'cosine':seal['cosine_threshold'],'ratio':seal['ratio_threshold']};score={'cosine':cosine,'ratio':ratio}
    accepts={k:v>=thresholds[k] for k,v in score.items()}
    if not np.array_equal(accepts['cosine'],original_accept):raise ValueError('Original gate changed')
    metrics={k:metric(v,thresholds[k],good,labels,groups) for k,v in score.items()}
    effects={'useful':bootstrap(good,accepts['cosine'][:n],accepts['ratio'][:n],[r['category'] for r in rr[:n]],SPEC['case_seed']),
        'ood_micro':bootstrap(None,accepts['cosine'][n:],accepts['ratio'][n:],labels,SPEC['case_seed']),
        'accepted_wrong':bootstrap(~good,accepts['cosine'][:n],accepts['ratio'][:n],[r['category'] for r in rr[:n]],SPEC['case_seed'])}
    changes=np.asarray([metrics['ratio']['ood_by_intent'][c]-metrics['cosine']['ood_by_intent'][c] for c in sorted(set(labels))])
    rng=np.random.default_rng(SPEC['intent_seed']);sampled=rng.integers(len(changes),size=(2000,len(changes)))
    effects['ood_macro']={'difference':float(changes.mean()),'paired_intent_cluster_95':np.quantile(changes[sampled].mean(axis=1),[.025,.975]).tolist()}
    curve,oracle=frontier(ratio,good,labels,metrics['cosine']['useful']-.005,.10)
    baseline_oracle=read(AUDIT/'numeric-summary.json')['oracle']
    mapping=read(AUDIT/'sample-mapping.json');review=read(AUDIT/'review-summary.json');byid={r['opaque_id']:r for r in mapping}
    slice_ids={'ai_both_unsupported':[r['opaque_id'] for r in review['opaque_judgments'] if r['stratum']=='unknown' and r['a_category']==r['b_category']=='unsupported'],
        'ai_flagged_unknown':review['strata']['unknown']['flagged_ids'],
        'ai_both_supported_unknown':[r['opaque_id'] for r in review['opaque_judgments'] if r['stratum']=='unknown' and r['a_category']==r['b_category']=='supported']}
    slices={name:{'n':len(ids),'ids':ids,**{k:{'accepted':int(a[[byid[i]['index'] for i in ids]].sum()),'fraction':float(a[[byid[i]['index'] for i in ids]].mean())} for k,a in accepts.items()},'scope':'Review-selected provisional AI slice, not independent confirmation or primary-cohort replacement'} for name,ids in slice_ids.items()}
    rng=np.random.default_rng(SPEC['calibration_seed']);sens=[];masks=[np.asarray(labels)==c for c in sorted(set(labels))]
    for _ in range(1000):
        ix=rng.integers(len(cal['ratio']),size=len(cal['ratio']));stats={}
        for k in ['cosine','ratio']:
            a=score[k]>=np.quantile(cal[k][ix],.05,method='lower');stats[k]=np.asarray([(good&a[:n]).mean(),np.mean([a[n:][mask].mean() for mask in masks]),((~good)&a[:n]).mean()])
        sens.append(stats['ratio']-stats['cosine'])
    criteria={'useful_floor':metrics['ratio']['useful']>=metrics['cosine']['useful']-.005,
        'macro_ood_ceiling':metrics['ratio']['ood_macro']<=.10,'accepted_wrong_nonincrease':metrics['ratio']['accepted_wrong']<=metrics['cosine']['accepted_wrong']}
    npz=ROOT/'development.npz';np.savez_compressed(npz,ratio=ratio,cosine=cosine,choices=pred,**{k+'_accepted':v for k,v in accepts.items()},**{'frontier_'+k:v for k,v in curve.items()})
    predictions=[{'id':r['id'],'text_sha256':digest(r['text']),'gold':r['category'],'choice':head['classes'][int(pred[i])],**{k+'_accepted':bool(v[i]) for k,v in accepts.items()}} for i,r in enumerate(rr)]
    write_new(ROOT/'predictions.json',predictions)
    write_new(ROOT/'summary.json',{'freeze_sha256':digest(f),'calibration_seal_sha256':digest(seal),'development_arrays_sha256':sha(npz),
        'predictions_sha256':digest(predictions),'metrics':metrics,'effects':effects,'candidate_oracle':oracle,'baseline_oracle':baseline_oracle,
        'criteria':criteria,'all_criteria_pass':all(criteria.values()),'review_slices':slices,
        'calibration_sensitivity':{'columns':['useful_difference','macro_ood_difference','accepted_wrong_difference'],
            'percentiles_2_5_50_97_5':np.quantile(sens,[.025,.5,.975],axis=0).tolist(),'scope':'Conditional threshold resampling; fixed fitting references/head/development scores, not new population confidence intervals'},
        'review_escalation_carried':True,'source_clarification_sha256':digest(read(CLARIFICATION)),
        'scope':SPEC['scope'],'no_promotion':True,'no_final_access':True,'cpu_seconds':time.process_time()-start})


if __name__=='__main__':
    parser=argparse.ArgumentParser();parser.add_argument('stage',choices=['clarify','freeze','calibrate','evaluate']);args=parser.parse_args()
    prior=sum(read(ROOT/name)['cpu_seconds'] for name in ['clarification.json','calibration-sealed.json','summary.json'] if (ROOT/name).exists())
    if FREEZE.exists():prior+=read(FREEZE)['cpu_seconds']
    remaining=math.floor(3600-prior)
    if remaining<=0:raise RuntimeError('Follow-up CPU budget exhausted')
    resource.setrlimit(resource.RLIMIT_CPU,(remaining,remaining))
    with threadpool_limits(limits=1):{'clarify':clarify,'freeze':freeze,'calibrate':calibrate,'evaluate':evaluate}[args.stage]()
