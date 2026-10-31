"""Source-bound numerical audit and preregistered effects, after final evaluation."""
import json
import math
import statistics
from collections import defaultdict
from pathlib import Path

from .adequacy import PROTOCOL
from .adequacy_data import partition,canonical
from .adequacy_evaluate import ROOT,job_record,normalized_scores,logits
from .benchmark import digest,write_new,percentile


def paired_effect(rows,baseline,candidate):
    """Class-stratified bootstrap of canonical groups, retaining all paired seeds."""
    import numpy as np
    a=np.asarray(baseline);b=np.asarray(candidate)
    if a.shape!=b.shape or a.shape!=(3,len(rows)):raise ValueError('Three paired seeds required')
    groups=defaultdict(list)
    for i,r in enumerate(rows):groups[canonical(r['text'])].append(i)
    grouped=list(groups.values());sizes=np.array([len(ix) for ix in grouped])
    contributions=np.array([(b[:,ix]-a[:,ix]).mean(axis=0).sum() for ix in grouped])
    strata=defaultdict(list)
    for i,ix in enumerate(grouped):
        strata[tuple(sorted({rows[j]['category'] for j in ix}))].append(i)
    rng=np.random.default_rng(PROTOCOL['bootstrap_seed']);values=[]
    for _ in range(PROTOCOL['bootstrap_samples']):
        ix=np.concatenate([rng.choice(g,size=len(g),replace=True) for g in strata.values()])
        values.append(float(contributions[ix].sum()/sizes[ix].sum()))
    effects=(b.mean(axis=1)-a.mean(axis=1)).tolist()
    return {'mean_difference':float(b.mean()-a.mean()),'seed_differences':effects,
        'paired_group_bootstrap_95':np.quantile(values,[.025,.975]).tolist(),
        'bootstrap_samples':PROTOCOL['bootstrap_samples'],'canonical_groups':len(grouped),
        'note':'Case sampling conditional on these three trained seeds; strata use group label sets, not extra independent datasets.'}


def accuracy_vectors(task,results):
    import numpy as np
    rows=partition(PROTOCOL['data_root'],task,'lockbox');expected=[r['id'] for r in rows]
    vectors=[]
    for r in sorted(results,key=lambda v:v['job']['seed']):
        by_id={p['id']:p for p in r['predictions']}
        if any(i not in by_id for i in expected):raise ValueError('Missing effect cases')
        vectors.append([int(by_id[i]['choice']==row['category']) for i,row in zip(expected,rows)])
    return rows,np.asarray(vectors,dtype=float)


def main():
    import hashlib
    import numpy as np
    from threadpoolctl import threadpool_limits
    sealed=job_record();completed=json.loads((ROOT/'final-complete.json').read_text())
    calibration_seal=json.loads((ROOT/'calibration-sealed.json').read_text())
    timing=json.loads((ROOT/'timing-complete.json').read_text())
    if completed['calibration_sealed_sha256']!=digest(calibration_seal) or timing['evaluation_jobs_sha256']!=digest(sealed):
        raise ValueError('Final provenance differs')
    results=[];archive={}
    for job in sealed['jobs']:
        path=ROOT/'final'/job['id'];r=json.loads((path/'result.json').read_text())
        listed=next(v for v in completed['results'] if v['job_id']==job['id'])
        if digest(r)!=listed['result_sha256'] or r['job']!=job:raise ValueError('Final result changed')
        rows=partition(PROTOCOL['data_root'],job['task'],'lockbox')
        if job['task']=='clinc150':rows+=partition(PROTOCOL['data_root'],job['task'],'ood_lockbox')
        if [p['id'] for p in r['predictions']]!=[p['id'] for p in rows]:raise ValueError('Final coverage differs')
        for row,p in zip(rows,r['predictions']):
            if p['gold']!=row['category'] or p['text_sha256']!=digest(row['text']) or p['group_sha256']!=digest(canonical(row['text'])):
                raise ValueError('Source-bound final labels or text differ')
        if len({p['id'] for p in r['predictions']})!=len(rows):raise ValueError('Duplicate case IDs')
        scorefile=path/'scores.npz'
        if hashlib.sha256(scorefile.read_bytes()).hexdigest()!=r['scores_sha256']:raise ValueError('Score arrays changed')
        calfile=ROOT/'calibration'/job['id']/'features.npz'
        if hashlib.sha256(calfile.read_bytes()).hexdigest()!=r['calibration']['features_sha256']:raise ValueError('Calibration arrays changed')
        cal_rows=partition(PROTOCOL['data_root'],job['task'],'calibration')
        fit=partition(PROTOCOL['data_root'],job['task'],'fit')
        if digest(fit)!=r['calibration']['fit_rows_sha256'] or digest(cal_rows)!=r['calibration']['calibration_rows_sha256']:
            raise ValueError('Calibration provenance differs')
        with np.load(calfile,allow_pickle=False) as arrays:
            if arrays['fit'].shape!=(len(fit),384) or arrays['calibration'].shape!=(len(cal_rows),384):raise ValueError('Calibration feature shapes differ')
            s=normalized_scores(arrays['calibration'],arrays['fit'])
            if not np.allclose(s,arrays['scores'],rtol=0,atol=1e-5):raise ValueError('Calibration cosine calculation differs')
            if float(np.quantile(s,.05,method='lower'))!=r['calibration']['threshold']:raise ValueError('Threshold differs')
            recorded=r['calibration']['rows']
            if len(recorded)!=len(cal_rows) or len({v['id'] for v in recorded})!=len(cal_rows):raise ValueError('Calibration row coverage differs')
            if any(v['id']!=row['id'] or v['text_sha256']!=digest(row['text']) or abs(v['score']-float(score))>1e-8
                for v,row,score in zip(recorded,cal_rows,arrays['scores'])):raise ValueError('Calibration rows differ')
        with np.load(scorefile,allow_pickle=False) as arrays:
            z=arrays['logits'];score=arrays['scores'];native=arrays['native_logits']
            if z.shape!=(len(rows),len(job['probe']['classes'])) or score.shape!=(len(rows),) or not np.isfinite(z).all() or not np.isfinite(score).all():
                raise ValueError('Invalid final scores')
            if (job['native'] is None and native.shape!=(0,0)) or (job['native'] is not None and (native.shape!=z.shape or job['native']['classes']!=job['probe']['classes'])):
                raise ValueError('Native head presence or classes differ')
            choices=z.argmax(axis=1);accepted=score>=r['calibration']['threshold']
            if native.size and (native.shape!=z.shape or not np.isfinite(native).all()):raise ValueError('Invalid native logits')
            known=np.array([row['category'] in job['probe']['classes'] for row in rows])
            good=np.array([job['probe']['classes'][int(i)]==row['category'] for i,row in zip(choices,rows)])
            native_good=np.array([job['native']['classes'][int(i)]==row['category'] for i,row in zip(native.argmax(axis=1),rows)]) if native.size else None
            expected={'n':len(rows),'known_n':int(known.sum()),'accepted':int(accepted.sum()),
                'correct':int(good.sum()),'correct_accepted':int((good&accepted).sum()),
                'known_correct':int(good[known].sum()),'known_accepted':int(accepted[known].sum()),
                'unknown_accepted':int(accepted[~known].sum()),'native_correct':int(native_good.sum()) if native_good is not None else None,
                'native_correct_accepted':int((native_good&accepted).sum()) if native_good is not None else None}
            if expected!=r['metrics']:raise ValueError('Reported metrics differ from arrays')
            if any(p['choice']!=job['probe']['classes'][int(i)] or p['accepted']!=bool(a) or abs(p['familiarity']-v)>1e-8
                   for p,i,a,v in zip(r['predictions'],choices,accepted,score)):raise ValueError('Reported decisions differ from arrays')
            if native.size and any(p['native_choice']!=job['native']['classes'][int(i)] for p,i in zip(r['predictions'],native.argmax(axis=1))):
                raise ValueError('Native decisions differ from arrays')
        results.append(r)
        # Numeric all-class arrays remain local, hash-bound; archive source-bound decisions and compact provenance.
        if 'selected' in job['tags'] or 'baseline' in job['tags']:
            archive[job['id']+'.json']={'job':{k:v for k,v in job.items() if k not in ['probe','native']},
                'probe_sha256':digest(job['probe']),'native_sha256':digest(job['native']) if job['native'] else None,
                'metrics':r['metrics'],'predictions':r['predictions'],'replay':r['replay'],
                'scores_sha256':r['scores_sha256'],'calibration':{k:v for k,v in r['calibration'].items() if k!='rows'}}
            archive[job['id']+'-probe.json']=job['probe']
    effects={};curves={};selected_metrics={};sensitivity={}
    overlap=json.loads(Path('benchmarks/runs/adequacy-v1-lexical/near-duplicate-audit.json').read_text())
    for task in PROTOCOL['tasks']:
        for kind in PROTOCOL['objectives']:
            group=[r for r in results if r['job']['task']==task and r['job']['objective']==kind and 'selected' in r['job']['tags']]
            if len(group)!=3:raise ValueError('Selected seed count differs')
            n=group[0]['metrics']['known_n'];selected_metrics[f'{task}/{kind}']={
                'seed_accuracy':[r['metrics']['known_correct']/n for r in sorted(group,key=lambda r:r['job']['seed'])],
                'mean_accuracy':statistics.mean(r['metrics']['known_correct']/n for r in group),
                'mean_supported_acceptance':statistics.mean(r['metrics']['known_accepted']/n for r in group),
                'mean_correct_supported_accepted':statistics.mean(r['metrics']['correct_accepted']/n for r in group),
                'mean_ood_false_acceptance':statistics.mean(r['metrics']['unknown_accepted']/1000 for r in group) if task=='clinc150' else None,
                'mean_native_accuracy':statistics.mean(r['metrics']['native_correct']/n for r in group) if kind!='supcon' else None}
            early=[r for r in results if r['job']['task']==task and r['job']['objective']==kind and r['job']['step']==200]
            late=[r for r in results if r['job']['task']==task and r['job']['objective']==kind and r['job']['step']==1600]
            rows,a=accuracy_vectors(task,early);_,b=accuracy_vectors(task,late)
            curves[f'{task}/{kind}']=paired_effect(rows,a,b)
        base=[r for r in results if r['job']['task']==task and r['job']['objective']=='supcon' and 'selected' in r['job']['tags']]
        target=[r for r in results if r['job']['task']==task and r['job']['objective']==sealed['challenger'] and 'selected' in r['job']['tags']]
        rows,a=accuracy_vectors(task,base);_,b=accuracy_vectors(task,target)
        effects[task]=paired_effect(rows,a,b)
        flagged={p['held_id'] for p in overlap['results'][task]['lockbox']['pairs']}
        keep=np.array([row['id'] not in flagged for row in rows])
        sensitivity[task]={'excluded_flagged_ids':sorted(flagged),'remaining_n':int(keep.sum()),
                          'paired_effect':paired_effect([row for row,k in zip(rows,keep) if k],a[:,keep],b[:,keep]),
                          'status':'Pre-outcome text-integrity sensitivity only; does not replace frozen primary criteria.'}
    expected_timing={(task,kind,seed,session) for task in PROTOCOL['tasks'] for kind in ['supcon',sealed['challenger']]
                     for seed in PROTOCOL['seeds'] for session in range(3)}
    observed={(v['task'],v['objective'],v['seed'],v['session']) for v in timing['measurements']}
    if observed!=expected_timing or len(observed)!=len(timing['measurements']):raise ValueError('Incomplete timing sessions')
    for task in PROTOCOL['tasks']:
        calibration_rows=partition(PROTOCOL['data_root'],task,'calibration')
        expected_ids={r['id'] for r in sorted(calibration_rows,key=lambda r:digest('adequacy-timing|'+r['id']))[:128]}
        for seed in PROTOCOL['seeds']:
            for session in range(3):
                pair=[v for v in timing['measurements'] if (v['task'],v['seed'],v['session'])==(task,seed,session)]
                if [r['id'] for r in pair[0]['requests']]!=[r['id'] for r in pair[1]['requests']]:raise ValueError('Timing request pairs differ')
                for v in pair:
                    job=next(j for j in sealed['jobs'] if j['id']==v['job_id'])
                    if 'selected' not in job['tags'] or (job['task'],job['seed'],job['objective'])!=(v['task'],v['seed'],v['objective']):raise ValueError('Timing checkpoint differs')
                    if v['n']!=128 or len(v['requests'])!=128 or {r['id'] for r in v['requests']}!=expected_ids:raise ValueError('Timing coverage differs')
                    ms=[r['ms'] for r in v['requests']]
                    if any(not math.isfinite(t) or t<=0 for t in ms):raise ValueError('Invalid timing samples')
                    if v['median_ms']!=percentile(ms,.5) or v['p95_ms']!=percentile(ms,.95):raise ValueError('Timing summaries differ')
    selected_jobs=[j for j in sealed['jobs'] if 'selected' in j['tags'] and j['objective'] in ['supcon',sealed['challenger']]]
    if {m['job_id'] for m in timing['memory']}!={j['id'] for j in selected_jobs} or len(timing['memory'])!=len(selected_jobs):raise ValueError('Memory cohort differs')
    shapes=True
    for m in timing['memory']:
        job=next(j for j in selected_jobs if j['id']==m['job_id'])
        expected_parameters=22713216+len(job['probe']['classes'])*385
        shapes=shapes and m['parameter_count']==expected_parameters and m['parameter_float32_bytes']==expected_parameters*4
    performance={}
    for task in PROTOCOL['tasks']:
        d={kind:statistics.mean(v['median_ms'] for v in timing['measurements'] if v['task']==task and v['objective']==kind)
           for kind in ['supcon',sealed['challenger']]}
        performance[task]={'mean_session_median_ms':d,'challenger_ratio':d[sealed['challenger']]/d['supcon']}
    t=sealed['challenger'];bank=effects['banking77']
    criteria={'bank_gain_ge_075pp':bank['mean_difference']>=.0075,
        'bank_interval_above_zero':bank['paired_group_bootstrap_95'][0]>0,
        'bank_all_seed_differences_positive':all(d>0 for d in bank['seed_differences']),
        'clinc_no_regression_over_05pp':effects['clinc150']['mean_difference']>=-.005,
        'no_correct_accepted_supported_loss':all(selected_metrics[f'{task}/{t}']['mean_correct_supported_accepted']>=selected_metrics[f'{task}/supcon']['mean_correct_supported_accepted'] for task in PROTOCOL['tasks']),
        'clinc_ood_false_acceptance_within_2pp':selected_metrics[f'clinc150/{t}']['mean_ood_false_acceptance']<=selected_metrics['clinc150/supcon']['mean_ood_false_acceptance']+.02,
        'latency_within_5pct_both_tasks':all(r['challenger_ratio']<=1.05 for r in performance.values()),
        'same_encoder_and_head_shape':bool(shapes)}
    frozen_metrics={r['job']['task']:r['metrics'] for r in results if r['job']['objective']=='frozen'}
    lexical={task:json.loads((ROOT/'lexical-final'/(task+'.json')).read_text()) for task in PROTOCOL['tasks']}
    from .adequacy_support import reconstruct
    for task,r in lexical.items():
        rows=partition(PROTOCOL['data_root'],task,'lockbox');path=Path('benchmarks/runs/adequacy-v1-lexical')/task
        if r['sealed_model']!=sealed['lexical'][task]:raise ValueError('Lexical provenance differs')
        for name,key in [('model.json','model_sha256'),('weights.npz','weights_sha256'),('replay.json','replay_sha256')]:
            if hashlib.sha256((path/name).read_bytes()).hexdigest()!=sealed['lexical'][task][key]:raise ValueError('Lexical sealed artifact changed')
        if [p['id'] for p in r['predictions']]!=[row['id'] for row in rows]:raise ValueError('Lexical coverage differs')
        for row,p in zip(rows,r['predictions']):
            if p['gold']!=row['category'] or p['text_sha256']!=digest(row['text']):raise ValueError('Lexical source labels differ')
        scorepath=ROOT/'lexical-final'/(task+'-scores.npz')
        if hashlib.sha256(scorepath.read_bytes()).hexdigest()!=r['scores_sha256']:raise ValueError('Lexical score artifact changed')
        v,(w,b),metadata=reconstruct(task,path)
        expected=np.asarray(v.transform([row['text'] for row in rows])@w.T+b)
        with np.load(scorepath,allow_pickle=False) as arrays:
            if not np.allclose(expected,arrays['scores'],rtol=0,atol=1e-8):raise ValueError('Lexical scores replay differs')
        choices=[metadata['classes'][int(i)] for i in expected.argmax(axis=1)]
        if choices!=[p['choice'] for p in r['predictions']] or r['correct']!=sum(c==row['category'] for c,row in zip(choices,rows)) or r['n']!=len(rows):
            raise ValueError('Lexical accuracy differs')
    summary={'challenger':t,'selected_metrics':selected_metrics,'primary_effects':effects,'adequacy_endpoints_exploratory':curves,
        'criteria':criteria,'all_upgrade_criteria_pass':all(criteria.values()),'performance':performance,
        'near_duplicate_sensitivity':sensitivity,
        'frozen_baseline_metrics':frozen_metrics,'lexical_metrics':{task:{'n':r['n'],'correct':r['correct'],'model':r['model']} for task,r in lexical.items()},
        'jobs_verified':len(results),'numeric_arrays_local':True,'choices_sha256':sealed['choices_sha256'],
        'evaluation_jobs_sha256':digest(sealed),'calibration_sealed_sha256':digest(calibration_seal),
        'audit':'Source-bound IDs/gold/text/groups, hashes, all-class logits, calibration cosines/quantiles, gates and primary effects checked; runner replayed all cohorts from saved encoders.',
        'limitations':['BANKING lockbox is procedurally held out for new fits after historical task exposure; public pretraining exposure unknown.',
            'Two task-specific heads, not a general supplied-choice model.',
            'Bootstrap conditional on three seeds; native heads and endpoint effects exploratory; bounded search not convergence proof.',
            'Calibration retains 95% of calibration inputs; transferred rejection has no population guarantee.',
            'Local latency and memory measurements are not deployment guarantees.']}
    out=Path('benchmarks/results/adequacy-v1');out.mkdir(exist_ok=False)
    for name,value in archive.items():write_new(out/name,value)
    for task,value in lexical.items():write_new(out/(task+'-lexical.json'),value)
    write_new(out/'timing.json',timing)
    write_new('benchmarks/results/adequacy-v1-summary.json',summary)
    print(json.dumps({'selected_metrics':selected_metrics,'effects':effects,'criteria':criteria,'performance':performance},indent=2))


if __name__=='__main__':main()
