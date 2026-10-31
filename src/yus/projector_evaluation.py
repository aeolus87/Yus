"""Sealed final evaluation and fixed factorial analyses, no model selection."""
import gc
from collections import defaultdict
from pathlib import Path
import numpy as np
from . import adequacy as a
from .projector_data import ROOT,read,sha,partition
from .projector_experiment import SPEC,check,choices,model
from .adequacy_evaluate import evaluate_arrays,normalized_scores
from .adequacy_audit import paired_effect
from .adequacy_data import canonical
from .benchmark import digest,write_new


def evaluate():
    import torch
    c=choices();cal_seal=read(ROOT/'calibration-sealed.json')
    if cal_seal['choices_sha256']!=digest(c) or len(cal_seal['records'])!=12 or {r['job_id'] for r in cal_seal['records']}!={j['id'] for j in c['jobs']}:raise ValueError('Calibration seal differs')
    fit=partition('fit');cal=partition('calibration');rows=partition('test_id')+partition('test_ood');out=ROOT/'final';out.mkdir();results=[]
    for j in c['jobs']:
        cr=next(r for r in cal_seal['records'] if r['job_id']==j['id']);p=ROOT/'calibration'/(j['id']+'.npz')
        if cr['job_sha256']!=digest(j) or cr['features_sha256']!=sha(p) or cr['fit_rows_sha256']!=digest(fit) or cr['cal_rows_sha256']!=digest(cal):raise ValueError('Calibration source differs')
        with np.load(p,allow_pickle=False) as v:xf=v['fit'].copy();xc=v['calibration'].copy();cs=v['scores'].copy()
        if float(np.quantile(cs,.05,method='lower'))!=cr['threshold']:raise ValueError('Threshold differs')
        m=model(j);x=a.encode(m,a.Cache(m,'projector',rows),'mps');arrays,pred,metrics=evaluate_arrays(rows,x,xf,j,cr['threshold'])
        del m;gc.collect();torch.mps.empty_cache()
        m=model(j);xfr=a.encode(m,a.Cache(m,'projector',fit),'mps');xcr=a.encode(m,a.Cache(m,'projector',cal),'mps');xr=a.encode(m,a.Cache(m,'projector',rows),'mps');ar,pr,mr=evaluate_arrays(rows,xr,xfr,j,cr['threshold'])
        for xx,yy,tol in [(x,xr,1e-5),(xf,xfr,1e-5),(xc,xcr,1e-5),(cs,normalized_scores(xcr,xfr),1e-5),(arrays['logits'],ar['logits'],1e-4),(arrays['scores'],ar['scores'],1e-5)]:
            if not np.allclose(xx,yy,rtol=0,atol=tol):raise ValueError('Replay differs')
        if metrics!=mr or [(p['choice'],p['accepted']) for p in pred]!=[(p['choice'],p['accepted']) for p in pr]:raise ValueError('Replay decisions differ')
        scorepath=out/(j['id']+'.npz');np.savez_compressed(scorepath,features=x,logits=arrays['logits'],scores=arrays['scores'])
        r={'job':j,'calibration':cr,'metrics':metrics,'predictions':pred,'scores_sha256':sha(scorepath),'full_replay_passed':True}
        write_new(out/(j['id']+'.json'),r);results.append({'job_id':j['id'],'result_sha256':digest(r)})
        print(__import__('json').dumps({'evaluated':j['id'],'metrics':metrics}),flush=True)
        del m,x,xf,xc,xfr,xcr,xr;gc.collect();torch.mps.empty_cache()
    write_new(ROOT/'final-complete.json',{'calibration_sha256':digest(cal_seal),'results':results})


def analyze():
    c=choices();completion=read(ROOT/'final-complete.json');cal=read(ROOT/'calibration-sealed.json');rows=partition('test_id');ood=partition('test_ood');n=len(rows);vectors={};metrics={};records={}
    if completion['calibration_sha256']!=digest(cal):raise ValueError('Final seal differs')
    for arm in SPEC['arms']:
        vv=defaultdict(list);rr=[]
        for seed in SPEC['seeds']:
            jid=arm+'-'+str(seed);r=read(ROOT/'final'/(jid+'.json'));j=next(j for j in c['jobs'] if j['id']==jid)
            if r['job']!=j or digest(r)!=next(v['result_sha256'] for v in completion['results'] if v['job_id']==jid) or sha(ROOT/'final'/(jid+'.npz'))!=r['scores_sha256']:raise ValueError('Result differs')
            pred=r['predictions']
            if len(pred)!=n+len(ood) or any(p['id']!=row['id'] or p['gold']!=row['category'] or p['text_sha256']!=digest(row['text']) for p,row in zip(pred,rows+ood)):raise ValueError('Source binding differs')
            good=np.asarray([p['choice']==p['gold'] for p in pred[:n]]);accept=np.asarray([p['accepted'] for p in pred[:n]]);oa=np.asarray([p['accepted'] for p in pred[n:]])
            for name,v in [('correct',good),('useful',good&accept),('coverage',accept),('ood',oa)]:vv[name].append(v.astype(float))
            rr.append(r)
        vectors[arm]={k:np.asarray(v) for k,v in vv.items()};records[arm]=rr
        metrics[arm]={k:float(v.mean()) for k,v in vectors[arm].items()}
        metrics[arm]['per_seed']=[{'seed':s,**{k:float(v[i].mean()) for k,v in vectors[arm].items()}} for i,s in enumerate(SPEC['seeds'])]
    direct,projected=SPEC['primary'];effects={k:paired_effect(ood if k=='ood' else rows,vectors[direct][k],vectors[projected][k]) for k in ['correct','useful','coverage','ood']}
    interaction={k:paired_effect(ood if k=='ood' else rows,vectors['projected_supcon'][k]-vectors['direct_supcon'][k],vectors[projected][k]-vectors[direct][k]) for k in ['correct','useful','ood']}
    flags=read(ROOT/'manifest.json')['near_duplicate_audit'];sensitivity={}
    for key,rr in [('test_id',rows),('test_ood',ood)]:
        flagged={x['id'] for x in flags[key]['flagged']};keep=np.asarray([r['id'] not in flagged for r in rr]);field='ood' if key=='test_ood' else 'useful'
        sensitivity[key]={'remaining':int(keep.sum()),'excluded':len(flagged),'effect':paired_effect([r for r,k in zip(rr,keep) if k],vectors[direct][field][:,keep],vectors[projected][field][:,keep]) if keep.any() else None}
    # Cluster-resampling uncertainty over the particular heldout intents, separate from request bootstrap.
    classes=sorted({r['category'] for r in ood});rng=np.random.default_rng(SPEC['intent_seed']);values=[];per_intent={}
    for label in classes:
        ix=np.asarray([i for i,r in enumerate(ood) if r['category']==label]);per_intent[label]={'n':len(ix),'direct_far':float(vectors[direct]['ood'][:,ix].mean()),'projected_far':float(vectors[projected]['ood'][:,ix].mean())}
    for _ in range(SPEC['intent_cluster_resamples']):
        sampled=rng.choice(classes,size=len(classes),replace=True);ix=np.concatenate([np.flatnonzero([r['category']==label for r in ood]) for label in sampled]);values.append(float((vectors[projected]['ood'][:,ix]-vectors[direct]['ood'][:,ix]).mean()))
    # Paired calibration canonical-group resampling, holding final cases fixed.
    calrows=partition('calibration');groups=defaultdict(list)
    for i,r in enumerate(calrows):groups[canonical(r['text'])].append(i)
    groups=list(groups.values());cached={}
    for arm in [direct,projected]:
        cached[arm]=[]
        for r in records[arm]:
            jid=r['job']['id']
            with np.load(ROOT/'calibration'/(jid+'.npz'),allow_pickle=False) as v:cs=v['scores'].copy()
            with np.load(ROOT/'final'/(jid+'.npz'),allow_pickle=False) as v:fs=v['scores'].copy()
            cached[arm].append((cs,fs))
    rng=np.random.default_rng(SPEC['cal_seed']);useful_values=[];ood_values=[]
    for _ in range(SPEC['cal_resamples']):
        ix=np.concatenate([groups[i] for i in rng.integers(len(groups),size=len(groups))]);stats={}
        for arm in [direct,projected]:
            vals=[]
            for i,(cs,fs) in enumerate(cached[arm]):
                accept=fs>=float(np.quantile(cs[ix],.05,method='lower'));vals.append((float((accept[:n]*vectors[arm]['correct'][i]).mean()),float(accept[n:].mean())))
            stats[arm]=np.mean(vals,axis=0)
        diff=stats[projected]-stats[direct];useful_values.append(diff[0]);ood_values.append(diff[1])
    timing=read(ROOT/'timing-complete.json')
    criteria={'useful_gain_ge_05pp':effects['useful']['mean_difference']>=.005,'useful_interval_positive':effects['useful']['paired_group_bootstrap_95'][0]>0,
       'all_useful_seed_gains_positive':all(v>0 for v in effects['useful']['seed_differences']),
       'accuracy_noninferiority_lower_bound_ge_minus05pp':effects['correct']['paired_group_bootstrap_95'][0]>=-.005,
       'ood_noninferiority_upper_bound_le_2pp':effects['ood']['paired_group_bootstrap_95'][1]<=.02,
       'latency_ratio_le_1_05':timing['ratio']<=1.05,'same_export_schema_and_params':timing['same_export_schema_and_params']}
    write_new(ROOT/'summary.json',{'freeze_sha256':digest(check()),'choices_sha256':digest(c),'calibration_sha256':digest(cal),'final_complete_sha256':digest(completion),
       'metrics':metrics,'primary_effects':effects,'secondary_factorial_interaction':interaction,'near_duplicate_sensitivity':sensitivity,
       'per_unknown_intent':per_intent,'unknown_intent_cluster_effect_95':np.quantile(values,[.025,.975]).tolist(),
       'calibration_sensitivity':{'useful_effect_percentiles':np.quantile(useful_values,[.025,.5,.975]).tolist(),'ood_effect_percentiles':np.quantile(ood_values,[.025,.5,.975]).tolist(),'note':'Conditional calibration-group sensitivity on fixed final cases; not fresh population confidence interval.'},
       'timing':timing,'criteria':criteria,'all_gates_pass':all(criteria.values()),'no_promotion':True,
       'scope':'Synthetic same-generator open-set task; unknown template independence and public pretraining; conditional on20known/7unknown labels.'})

if __name__=='__main__':
    import argparse
    p=argparse.ArgumentParser();p.add_argument('stage',choices=['evaluate','analyze']);args=p.parse_args();{'evaluate':evaluate,'analyze':analyze}[args.stage]()
