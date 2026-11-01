"""Saved-score analysis and train-only two-scalar conditioning. No encoder loaded."""
from collections import Counter,defaultdict
import json
import math
from pathlib import Path

from .failure_diagnostic import stats,score_analysis
from .experiment_pipeline import metrics
from .corpus_v2 import digest,encode,immutable

ROOT=Path(__file__).resolve().parents[2]
OUT=ROOT/'research/applicability-v2-investigation'
RUN=ROOT/'benchmarks/runs/pipeline-v2/applicability-bce-01'
DIAG=ROOT/'benchmarks/runs/investigation-v1/factorial-01'


def analyze():
    import torch
    plan=json.loads((OUT/'headfit-plan.json').read_text());factorial=json.loads((DIAG/'factorial.json').read_text());scores=json.loads((DIAG/'scores.json').read_text())
    jobs={'train':'train.job.json','calibration':'calibration-baseline.job.json','development':'development-baseline.job.json'}
    parts={s:json.loads((RUN/f).read_text())['cases'] for s,f in jobs.items()}
    # Provenance lookup only; no evaluation case is passed to analysis/scoring.
    construction=json.loads((ROOT/'research/applicability-v2/construction-final.json').read_text())
    owner=json.loads((ROOT/'benchmarks/challenges/applicability-v2-owner-seed.json').read_text())
    provenance={r['id']:{'source':r['source'],'group':r['lineage_group'],'augmented':r['actions']!=r['original_actions']} for r in construction['selected']}
    provenance.update({r['id']:{'source':r['provenance']['source'],'group':r['provenance']['lineage_group'],'augmented':False} for r in owner['cases']})
    stratified={};feasibility={}
    for name,arm in factorial['arms'].items():
        stratified[name]={}
        for split,cases in parts.items():
            rows=scores[name][split];by={r['id']:r for r in rows};grouped={}
            for field in ['source','augmented']:
                labels=sorted({str(provenance[c['id']][field]) for c in cases})
                for label in labels:
                    selected=[c for c in cases if str(provenance[c['id']][field])==label]
                    grouped[field+':'+label]=score_analysis(selected,[by[c['id']] for c in selected],arm['cut'])
            stratified[name][split]=grouped
        dev=parts['development'];rows=scores[name]['development'];tops=[max(r['scores'].values()) for r in rows]
        cuts=sorted(set(tops+[min(tops)-1,max(tops)+1]));points=[{'cut':cut,**metrics(dev,rows,cut)} for cut in cuts]
        feasible=[p for p in points if p['unsupported_accepted']==0 and p['wrong_supported_accepted']/p['supported']<=.05]
        feasibility[name]={'scope':'Inspected-development feasibility upper bound, not a selected cutoff','max_correct_accepted_with_zero_none_and_wrong_supported_at_most_5pct':max((p['correct_accepted'] for p in feasible),default=0),'supported':61,'none':19,'any_cut_meets_useful_85pct_and_error_floors':any(p['correct_accepted']/p['supported']>=.85 for p in feasible),'forced_choice_useful_ceiling':factorial['arms'][name]['splits']['development']['metrics']['forced_correct']}
    # Build exact per-pair case weights on training only.
    train=parts['train'];by={r['id']:r for r in scores['original_prefixed']['train']};xs=[];ys=[];weights=[]
    for c in train:
        valid=set(c['valid_option_ids']);n_yes=len(valid);n_no=len(c['options'])-n_yes
        for o in c['options']:
            positive=o['id'] in valid;denom=(n_yes if positive else n_no)*(2 if n_yes and n_no else 1)*len(train)
            xs.append(by[c['id']]['cosines'][o['id']]);ys.append(float(positive));weights.append(1/denom)
    x=torch.tensor(xs,dtype=torch.float64);y=torch.tensor(ys,dtype=torch.float64);w=torch.tensor(weights,dtype=torch.float64)
    assert abs(float(w.sum())-1)<1e-12
    raw=torch.tensor(1.,dtype=torch.float64,requires_grad=True);bias=torch.tensor(0.,dtype=torch.float64,requires_grad=True)
    def objective():
        scale=torch.nn.functional.softplus(raw)
        if not torch.isfinite(scale) or not torch.isfinite(bias) or float(scale.detach())>100 or abs(float(bias.detach()))>100:raise ValueError('Head fit exceeded preregistered finite bounds')
        return (w*torch.nn.functional.binary_cross_entropy_with_logits(scale*x+bias,y,reduction='none')).sum()
    initial=objective();initial.backward();initial_gradient={'raw_scale':float(raw.grad),'bias':float(bias.grad)};initial_loss=float(initial.detach())
    optimizer=torch.optim.LBFGS([raw,bias],**{k:plan['optimizer'][k] for k in ['lr','max_iter','tolerance_grad','tolerance_change','line_search_fn']})
    def closure():optimizer.zero_grad();loss=objective();loss.backward();return loss
    optimizer.step(closure);optimizer.zero_grad();final=objective();final.backward()
    gradient=max(abs(float(raw.grad)),abs(float(bias.grad)));mass=float((w*y).sum());constant_logit=math.log(mass/(1-mass));constant_loss=-(mass*math.log(mass)+(1-mass)*math.log(1-mass))
    scale=float(torch.nn.functional.softplus(raw).detach());intercept=float(bias.detach());passed=gradient<=1e-6 and float(final.detach())<=constant_loss+1e-10
    result={'plan_sha256':digest((OUT/'headfit-plan.json').read_bytes()),'training_feature_input_sha256':digest((DIAG/'scores.json').read_bytes()),'training_cases':len(train),'pair_count':len(x),'positive_pairs':sum(ys),'effective_positive_loss_mass':mass,'initial_loss':initial_loss,'initial_gradient':initial_gradient,'constant_prior_logit':constant_logit,'constant_prior_loss':constant_loss,'fitted_loss':float(final.detach()),'fitted_scale':scale,'fitted_raw_scale':float(raw.detach()),'fitted_bias':intercept,'gradient_infinity_norm':gradient,'lbfgs_iterations':optimizer.state[raw].get('n_iter'),'passed_preregistered_checks':passed,'scope':'Fitted on training only. Positive affine head alone cannot repair ranking or independently recalibrated retention decisions.'}
    immutable(OUT/'headfit.json',result);immutable(OUT/'stratified-analysis.json',{'stratified':stratified,'development_threshold_feasibility':feasibility,'scope':'Retrospective analysis only; no cutoff selected, no evaluation scores.'})
    print(json.dumps(result,indent=2));print('Threshold feasibility:',feasibility)
    if not passed:raise ValueError('Head fit failed; no encoder control should run')
    return result

if __name__=='__main__':analyze()
