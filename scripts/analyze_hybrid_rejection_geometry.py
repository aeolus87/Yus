"""Post-outcome hypothesis generation only; never fits/selects a deployable model."""
import hashlib
import json
import random
from collections import defaultdict
from pathlib import Path

import numpy as np
from sklearn.metrics import roc_auc_score
from yus.adequacy_audit import paired_effect
from yus.benchmark import digest
from yus.hybrid_confirmation import ROOT,checked_rows,typo
from yus.adequacy_data import canonical


def read(p):return json.loads(Path(p).read_text())
def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()


def main():
    clean=checked_rows('test');n=len(clean);summary=read(ROOT/'summary.json');seeds=[87,137,2026]
    known={r['job_id']:r['sha256'] for r in summary['results']};data={};score_quality={};class_slices=defaultdict(lambda:defaultdict(int))
    for kind in ['supcon','hybrid']:
        group=[];quality=[]
        for seed in seeds:
            jid=f'hwu64-{kind}-{seed}';r=read(ROOT/'final'/(jid+'.json'));p=ROOT/'final'/(jid+'.npz')
            if digest(r)!=known[jid] or sha(p)!=r['scores_sha256']:raise ValueError('Bound result changed')
            pred=r['predictions'][:n]
            if [p['id'] for p in pred]!=[r['id'] for r in clean]:raise ValueError('Case alignment changed')
            with np.load(p,allow_pickle=False) as a:z=a['logits'][:n].copy();cos=a['scores'][:n].copy()
            good=np.asarray([p['choice']==p['gold'] for p in pred]);accept=np.asarray([p['accepted'] for p in pred])
            if not np.array_equal(accept,cos>=r['calibration']['threshold']):raise ValueError('Gate mismatch')
            margin=np.sort(z,axis=1)[:,-1]-np.sort(z,axis=1)[:,-2]
            exp=np.exp(z-z.max(axis=1,keepdims=True));msp=exp.max(axis=1)/exp.sum(axis=1)
            order=np.argsort(-cos,kind='stable');risk=np.cumsum(~good[order])/np.arange(1,n+1)
            quality.append({'seed':seed,'familiarity_correctness_auroc':float(roc_auc_score(good,cos)),
                'margin_correctness_auroc':float(roc_auc_score(good,margin)),'msp_correctness_auroc':float(roc_auc_score(good,msp)),
                'familiarity_aurc':float(risk.mean()),'risk_at_1016_accepted':float(risk[1015]),
                'median_familiarity':float(np.median(cos)),'threshold':r['calibration']['threshold']})
            group.append({'good':good,'accept':accept,'score':cos,'result':r})
        data[kind]=group;score_quality[kind]=quality
    a,b=data['supcon'],data['hybrid']
    vectors=lambda k,field:np.asarray([v[field] for v in data[k]],dtype=float)
    useful=lambda k:np.asarray([v['good']&v['accept'] for v in data[k]],dtype=float)
    transitions=defaultdict(int)
    for aa,bb in zip(a,b):
        fixed=~aa['good']&bb['good'];broken=aa['good']&~bb['good'];both=aa['good']&bb['good']
        for name,mask in {'fixed':fixed,'broken':broken,'fixed_and_hybrid_accepted':fixed&bb['accept'],
              'broken_and_supcon_accepted':broken&aa['accept'],'both_correct_lose_acceptance':both&aa['accept']&~bb['accept'],
              'both_correct_gain_acceptance':both&~aa['accept']&bb['accept']}.items():transitions[name]+=int(mask.sum())
        for i,r in enumerate(clean):
            out=class_slices[r['category']];out['repeated_n']+=1
            out['correct_delta']+=int(bb['good'][i])-int(aa['good'][i])
            out['accept_delta']+=int(bb['accept'][i])-int(aa['accept'][i])
            out['useful_delta']+=int(bb['good'][i]&bb['accept'][i])-int(aa['good'][i]&aa['accept'][i])
    swaps={}
    for classifier in ['supcon','hybrid']:
        for detector in ['supcon','hybrid']:
            swaps[classifier+'/'+detector]=float(np.asarray([c['good']&d['accept'] for c,d in zip(data[classifier],data[detector])]).mean())
    swapped=np.asarray([bb['good']&aa['accept'] for aa,bb in zip(a,b)],dtype=float)
    # Paired calibration-group resampling explores threshold instability on fixed inspected test scores.
    # It is not a fresh test, a method-selection mechanism, or a population confidence interval.
    cal=checked_rows('calibration');groups=defaultdict(list)
    for i,r in enumerate(cal):groups[canonical(r['text'])].append(i)
    grouped=list(groups.values());rng=np.random.default_rng(20261103);cal_scores={}
    for kind in ['supcon','hybrid']:
        cal_scores[kind]=[]
        for v in data[kind]:
            jid=v['result']['job']['id'];p=ROOT/'calibration'/(jid+'.npz')
            if sha(p)!=v['result']['calibration']['features_sha256']:raise ValueError('Calibration arrays changed')
            with np.load(p,allow_pickle=False) as x:cal_scores[kind].append(x['scores'].copy())
    attenuation={};fit_rows=checked_rows('fit');classes=sorted({r['category'] for r in fit_rows});class_ix={c:[i for i,r in enumerate(fit_rows) if r['category']==c] for c in classes}
    for kind in ['supcon','hybrid']:
        attenuation[kind]=[]
        for v in data[kind]:
            jid=v['result']['job']['id']
            with np.load(ROOT/'calibration'/(jid+'.npz'),allow_pickle=False) as xx:feature=xx['fit'].copy()
            feature=feature/np.linalg.norm(feature,axis=1,keepdims=True);rng_batch=random.Random(20261104);q=[]
            for _ in range(100):
                batch=[i for c in rng_batch.sample(classes,16) for i in rng_batch.sample(class_ix[c],2)]
                sim=feature[batch]@feature[batch].T/.1;np.fill_diagonal(sim,-np.inf)
                ee=np.exp(sim-np.max(sim,axis=1,keepdims=True));prob=ee/ee.sum(axis=1,keepdims=True)
                q.extend((1-prob[np.arange(32),np.arange(32)^1]).tolist())
            attenuation[kind].append({'seed':v['result']['job']['seed'],'q_percentiles_1_5_50_95_99':np.quantile(q,[.01,.05,.5,.95,.99]).tolist(),'mean_q':float(np.mean(q)), 'note':'Final checkpoint cached fitting-feature evaluation-mode proxy,100paired balanced32-row batches; not training/dropout gradients or early optimization dynamics.'})
    sensitivity=[]
    for _ in range(1000):
        ix=np.concatenate([grouped[i] for i in rng.integers(len(grouped),size=len(grouped))]);values={}
        for kind in ['supcon','hybrid']:
            values[kind]=np.mean([(v['good']&(v['score']>=float(np.quantile(cs[ix],.05,method='lower')))).mean() for v,cs in zip(data[kind],cal_scores[kind])])
        sensitivity.append(values['hybrid']-values['supcon'])
    report={'status':'Post-outcome exploratory diagnosis; no model/threshold/prediction changes or confirmation claim.',
       'source_summary_sha256':digest(summary),'script_sha256':sha(__file__),'case_count':n,'paired_seeds':seeds,
       'correct_accepted_effect':paired_effect(clean,useful('supcon'),useful('hybrid')),
       'acceptance_effect':paired_effect(clean,vectors('supcon','accept'),vectors('hybrid','accept')),
       'transitions_repeated_across_seeds':dict(transitions),'score_quality':score_quality,'class_slices_repeated':dict(class_slices),
       'offline_classifier_detector_swap_useful_fraction':swaps,
       'swapped_hybrid_vs_original_hybrid':paired_effect(clean,useful('hybrid'),swapped),
       'swapped_hybrid_vs_original_supcon':paired_effect(clean,useful('supcon'),swapped),
       'dcl_final_feature_attenuation_proxy':attenuation,
       'calibration_group_resampling_sensitivity':{'resamples':1000,'seed':20261103,'groups':len(grouped),
            'effect_025_50_975':np.quantile(sensitivity,[.025,.5,.975]).tolist(),
            'note':'Conditional on fixed trained models and inspected test cases, paired canonical-group calibration resamples only; not a confidence interval for a new method or new population.'},
       'limits':['Two-reader swaps require two encoders; no unchanged serving cost/OOS claim.',
            'Correctness AUROC and supported-input risk do not measure OOS detection.',
            'Original gate remains failed; useful-answer interval containing zero means harm is not statistically established.',
            'Score scale differences alone are not explanatory because each encoder was separately calibrated.',
            'Class slices and matched coverage1016 are exploratory, not selection or class significance.']}
    out=Path('research/hybrid-rejection-diagnosis-v1.json');out.write_text(json.dumps(report,indent=2)+'\n')
    print(json.dumps({k:report[k] for k in ['correct_accepted_effect','acceptance_effect','transitions_repeated_across_seeds','offline_classifier_detector_swap_useful_fraction','calibration_group_resampling_sensitivity']},indent=2))


if __name__=='__main__':main()
