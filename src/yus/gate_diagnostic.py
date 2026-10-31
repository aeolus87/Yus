"""Frozen two-score retrospective diagnostic; no training or deployed changes."""
import argparse
import hashlib
import json
from collections import defaultdict
from pathlib import Path

import numpy as np
from threadpoolctl import threadpool_limits
from .adequacy import PROTOCOL
from .adequacy_data import partition,canonical
from .adequacy_evaluate import ROOT as OLD,job_record,logits,normalized_scores
from .adequacy_audit import paired_effect
from .benchmark import digest,write_new
from .hybrid_confirmation import ROOT as HWU,choices,checked_rows,typo

ROOT=Path('benchmarks/runs/gate-diagnostic-v1')
FREEZE=Path('benchmarks/models/gate-diagnostic-v1-freeze.json')
SPEC={'scores':['cosine','margin'],'seeds':[87,137,2026],'tasks':['banking77','clinc150','hwu64'],
 'quantile':.05,'quantile_method':'lower','acceptance':'score >= threshold',
 'bootstrap_samples':2000,'bootstrap_seed':20261101,'calibration_resamples':1000,'calibration_seed':20261106,
 'curves_coverage':[.01,.05,.10,.25,.50,.75,.90,.95,.99,1.],
 'stop':'Exactly two scores; no model/head changes, threshold tuning, extra methods or promotion.',
 'interpretation':'All evaluation cohorts inspected; retrospective diagnostic, never fresh confirmation.'}


def read(p):return json.loads(Path(p).read_text())
def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def code_hash():
    names=['gate_diagnostic.py','adequacy.py','adequacy_data.py','adequacy_evaluate.py','adequacy_audit.py',
           'benchmark.py','familiarity.py','hybrid_confirmation.py']
    return digest({n:sha(Path(__file__).parent/n) for n in names})

def margin(z):
    if z.ndim!=2 or z.shape[1]<2 or not np.isfinite(z).all():raise ValueError('Invalid class scores')
    top=np.partition(z,-2,axis=1)[:,-2:]
    return top.max(axis=1)-top.min(axis=1)


def definitions():
    old=job_record();hwu=choices();jobs=[]
    for j in old['jobs']:
        if j['objective']=='hybrid' and 'selected' in j['tags']:
            jobs.append({'job':j,'origin':'adequacy','calibration':str(OLD/'calibration'/j['id']/'features.npz'),
                'result':str(OLD/'final'/j['id']/'result.json'),'scores':str(OLD/'final'/j['id']/'scores.npz')})
    for j in hwu['jobs']:
        if j['objective']=='hybrid':jobs.append({'job':j,'origin':'hwu','calibration':str(HWU/'calibration'/(j['id']+'.npz')),
                'result':str(HWU/'final'/(j['id']+'.json')),'scores':str(HWU/'final'/(j['id']+'.npz'))})
    if {(v['job']['task'],v['job']['seed']) for v in jobs}!={(t,s) for t in SPEC['tasks'] for s in SPEC['seeds']} or len(jobs)!=9:raise ValueError('Job coverage differs')
    return sorted(jobs,key=lambda v:(v['job']['task'],v['job']['seed']))


def get_rows(task,name):
    if task=='hwu64':
        clean=checked_rows('test')
        return checked_rows(name) if name in ['fit','calibration'] else clean if name=='id' else [typo(r) for r in clean]
    if name in ['fit','calibration','id','ood_original']:
        return partition(PROTOCOL['data_root'],task,{'id':'lockbox','ood_original':'ood_lockbox'}.get(name,name))
    return read('benchmarks/runs/hybrid-rejection-v1/rows.json')


def source_files():
    files={str(Path(PROTOCOL['data_root'])/'manifest.json'),'benchmarks/adequacy-v1-data-manifest.json','benchmarks/hybrid-confirmation-v1-data-manifest.json','benchmarks/models/hybrid-confirmation-v1-freeze.json'}
    for d in definitions():
        for k in ['calibration','result','scores']:files.add(d[k])
        files.add(d['job']['weights'])
        task=d['job']['task']
        if task=='hwu64':files.update(str(HWU/'data'/(k+'.json')) for k in ['fit','calibration','test'])
        else:files.update(str(Path(PROTOCOL['data_root'])/task/(k+'.json')) for k in ['fit','calibration','lockbox'])
        if task=='clinc150':
            files.add(str(Path(PROTOCOL['data_root'])/task/'ood_lockbox.json'))
            files.update(['benchmarks/runs/hybrid-rejection-v1/rows.json','benchmarks/runs/hybrid-rejection-v1/manifest.json','benchmarks/runs/hybrid-rejection-v1/summary.json'])
            files.update(str(Path('benchmarks/runs/hybrid-rejection-v1/final')/(d['job']['id']+ext)) for ext in ['.json','.npz'])
    files.update(str(OLD/p) for p in ['evaluation-jobs-sealed.json','calibration-sealed.json','final-complete.json'])
    files.update(str(HWU/p) for p in ['choices-sealed.json','calibration-sealed.json','summary.json','manifest.json'])
    return sorted(files)


def prepare():
    ROOT.mkdir(parents=True,exist_ok=False)
    bindings={p:sha(p) for p in source_files()}
    # Compact references, not another copy of all classifier coefficients.
    jobs=[{'job_id':d['job']['id'],'job_sha256':digest(d['job']),'task':d['job']['task'],'seed':d['job']['seed']} for d in definitions()]
    record={'spec':SPEC,'jobs':jobs,'source_files':bindings,'implementation_sha256':code_hash(),
       'brief_sha256':sha('benchmarks/GATE_DIAGNOSTIC_V1_BRIEF.md')}
    write_new(FREEZE,record);print(json.dumps({'jobs':len(jobs),'bound_files':len(bindings)}))


def check():
    f=read(FREEZE)
    if f['spec']!=SPEC or f['implementation_sha256']!=code_hash() or f['brief_sha256']!=sha('benchmarks/GATE_DIAGNOSTIC_V1_BRIEF.md'):raise ValueError('Frozen diagnostic changed')
    for p,h in f['source_files'].items():
        if sha(p)!=h:raise ValueError('Source changed: '+p)
    expected=[{'job_id':d['job']['id'],'job_sha256':digest(d['job']),'task':d['job']['task'],'seed':d['job']['seed']} for d in definitions()]
    if expected!=f['jobs']:raise ValueError('Job binding changed')
    return f


def original_result(d):
    r=read(d['result']);j=d['job']
    if d['origin']=='adequacy':
        completion=read(OLD/'final-complete.json');seal=read(OLD/'calibration-sealed.json')
        if completion['calibration_sealed_sha256']!=digest(seal):raise ValueError('Original completion seal differs')
        expected=next(x['result_sha256'] for x in completion['results'] if x['job_id']==j['id'])
    else:
        completion=read(HWU/'summary.json');seal=read(HWU/'calibration-sealed.json')
        if completion['calibration_sha256']!=digest(seal):raise ValueError('HWU completion seal differs')
        expected=next(x['sha256'] for x in completion['results'] if x['job_id']==j['id'])
    cr=next(x for x in seal['records'] if x['job_id']==j['id'])
    if digest(r)!=expected or r['job']!=j or r['calibration']!=cr or cr['job_sha256']!=digest(j):raise ValueError('Original result/calibration provenance differs')
    return r


def calibration_state(d):
    r=original_result(d);j=d['job'];cal=r['calibration']
    if r['job']!=j or sha(d['calibration'])!=cal['features_sha256']:raise ValueError('Original calibration differs')
    with np.load(d['calibration'],allow_pickle=False) as v:xf=v['fit'].copy();xc=v['calibration'].copy();score=v['scores'].copy()
    fit=get_rows(j['task'],'fit');rows=get_rows(j['task'],'calibration')
    if xf.shape!=(len(fit),384) or xc.shape!=(len(rows),384) or score.shape!=(len(rows),) or not np.isfinite(xf).all() or not np.isfinite(xc).all():raise ValueError('Calibration feature shape/source differs')
    if d['origin']=='adequacy' and (cal['fit_rows_sha256']!=digest(fit) or cal['calibration_rows_sha256']!=digest(rows)):raise ValueError('Calibration source identities differ')
    recomputed=normalized_scores(xc,xf)
    if not np.allclose(score,recomputed,rtol=0,atol=1e-5):raise ValueError('Cosine calibration replay differs')
    q=float(np.quantile(score,.05,method='lower'))
    if q!=cal['threshold']:raise ValueError('Old threshold differs')
    if len(score)!=len(get_rows(j['task'],'calibration')):raise ValueError('Calibration source count differs')
    return {'cosine':score,'margin':margin(logits(xc,j['probe']))},q


def calibrate():
    f=check();records=[]
    for d in definitions():
        scores,old=calibration_state(d)
        thresholds={k:float(np.quantile(v,.05,method='lower')) for k,v in scores.items()}
        if thresholds['cosine']!=old:raise ValueError('Control threshold changed')
        records.append({'job_id':d['job']['id'],'job_sha256':digest(d['job']),'thresholds':thresholds,
            'calibration_accepted':{k:int((v>=thresholds[k]).sum()) for k,v in scores.items()},
            'calibration_scores_sha256':{k:digest(v.tolist()) for k,v in scores.items()}})
    write_new(ROOT/'thresholds-sealed.json',{'freeze_sha256':digest(f),'records':records,'retrospective':True})
    print(json.dumps({'thresholds_sealed':len(records)}))


def bound_arrays(d):
    r=original_result(d);j=d['job'];task=j['task']
    if r['job']!=j or sha(d['scores'])!=r['scores_sha256']:raise ValueError('Final arrays changed')
    rr=get_rows(task,'id')+(get_rows(task,'typo') if task=='hwu64' else get_rows(task,'ood_original') if task=='clinc150' else [])
    with np.load(d['scores'],allow_pickle=False) as v:z=v['logits'].copy();cos=v['scores'].copy()
    def bind(rows,pred,z,cos):
        if z.shape!=(len(rows),len(j['probe']['classes'])) or cos.shape!=(len(rows),) or not np.isfinite(z).all() or not np.isfinite(cos).all() or len(pred)!=len(rows):raise ValueError('Score shape/coverage differs')
        choices=z.argmax(axis=1)
        for i,(row,p) in enumerate(zip(rows,pred)):
            if p['id']!=row['id'] or p['text_sha256']!=digest(row['text']) or p['gold']!=row['category'] or p['choice']!=j['probe']['classes'][int(choices[i])]:raise ValueError('Source/decision binding differs')
            if p['accepted']!=bool(cos[i]>=r['calibration']['threshold']) or abs(p['familiarity']-cos[i])>1e-8:raise ValueError('Original gate changed')
        return np.asarray([j['probe']['classes'][int(i)]==row['category'] for i,row in zip(choices,rows)])
    good=bind(rr,r['predictions'],z,cos);n=len(get_rows(task,'id'))
    out=[('id',rr[:n],good[:n],{'cosine':cos[:n],'margin':margin(z[:n])})]
    if len(rr)>n:out.append(('typo' if task=='hwu64' else 'ood_original',rr[n:],good[n:],{'cosine':cos[n:],'margin':margin(z[n:])}))
    if task=='clinc150':
        extra=Path('benchmarks/runs/hybrid-rejection-v1/final');e=read(extra/(j['id']+'.json'));p=extra/(j['id']+'.npz')
        if digest(e)!=read('benchmarks/runs/hybrid-rejection-v1/summary.json')['result_sha256'][j['id']]:raise ValueError('Extra OOS completion differs')
        if e['job_sha256']!=digest(j) or e['threshold']!=r['calibration']['threshold'] or e['scores_sha256']!=sha(p):raise ValueError('Extra OOS differs')
        with np.load(p,allow_pickle=False) as v:ez=v['logits'].copy();ec=v['scores'].copy()
        rows=get_rows(task,'ood_extra');eg=bind(rows,e['predictions'],ez,ec)
        out.append(('ood_extra',rows,eg,{'cosine':ec,'margin':margin(ez)}))
    return out


def quality(rows,good,score,threshold,ood=False):
    accept=score>=threshold
    if ood:return {'n':len(rows),'false_accepted':int(accept.sum()),'false_acceptance':float(accept.mean())},accept,None
    order=np.lexsort((np.asarray([r['id'] for r in rows]),-score));risk=np.cumsum(~good[order])/np.arange(1,len(rows)+1)
    curve=[{'coverage_requested':c,'accepted_n':max(1,int(np.ceil(c*len(rows)))),'coverage':max(1,int(np.ceil(c*len(rows))))/len(rows),
            'selective_error':float(risk[max(1,int(np.ceil(c*len(rows))))-1])} for c in SPEC['curves_coverage']]
    return {'n':len(rows),'correct':int(good.sum()),'accuracy':float(good.mean()),'accepted':int(accept.sum()),
            'coverage':float(accept.mean()),'correct_accepted':int((good&accept).sum()),'useful_fraction':float((good&accept).mean()),
            'wrong_accepted':int((~good&accept).sum()),'wrong_accepted_fraction':float((~good&accept).mean()),
            'selective_error':float((~good&accept).sum()/accept.sum()) if accept.any() else None,
            'aurc':float(risk.mean()),'risk_coverage':curve},accept,order


def evaluate():
    f=check();sealed=read(ROOT/'thresholds-sealed.json')
    if sealed['freeze_sha256']!=digest(f):raise ValueError('Threshold freeze differs')
    expected_ids={d['job']['id'] for d in definitions()}
    if len(sealed['records'])!=9 or {r['job_id'] for r in sealed['records']}!=expected_ids:raise ValueError('Threshold record coverage differs')
    out=ROOT/'results';out.mkdir(exist_ok=False);groups=defaultdict(list);sensitivity=defaultdict(list)
    for d in definitions():
        j=d['job'];t=next(v for v in sealed['records'] if v['job_id']==j['id'])
        if t['job_sha256']!=digest(j):raise ValueError('Threshold job differs')
        cal,old=calibration_state(d)
        if t['calibration_scores_sha256']!={k:digest(v.tolist()) for k,v in cal.items()} or t['thresholds']!={k:float(np.quantile(v,.05,method='lower')) for k,v in cal.items()}:raise ValueError('Threshold/scores differ')
        cohorts=bound_arrays(d);calrows=get_rows(j['task'],'calibration');cg=defaultdict(list)
        for i,row in enumerate(calrows):cg[canonical(row['text'])].append(i)
        grouped=list(cg.values());rng=np.random.default_rng(SPEC['calibration_seed']);sample_thresholds=[]
        for _ in range(SPEC['calibration_resamples']):
            ix=np.concatenate([grouped[i] for i in rng.integers(len(grouped),size=len(grouped))])
            sample_thresholds.append({k:float(np.quantile(v[ix],.05,method='lower')) for k,v in cal.items()})
        for name,rows,good,scores in cohorts:
            ood=name.startswith('ood');methods={};masks={};orders={}
            for k in SPEC['scores']:methods[k],masks[k],orders[k]=quality(rows,good,scores[k],t['thresholds'][k],ood)
            if not ood and methods['cosine']['correct']!=methods['margin']['correct']:raise ValueError('Classifier changed')
            paired=[]
            for row,g,cs,ms,ca,ma in zip(rows,good,scores['cosine'],scores['margin'],masks['cosine'],masks['margin']):
                paired.append({'id':row['id'],'text_sha256':digest(row['text']),'gold':row['category'],'correct':bool(g),
                    'cosine':float(cs),'margin':float(ms),'cosine_accepted':bool(ca),'margin_accepted':bool(ma)})
            matched=None
            if not ood:
                n=methods['cosine']['accepted']
                matched={'accepted_n':n,'coverage':n/len(rows),'cosine_selective_error':float((~good[orders['cosine'][:n]]).mean()) if n else None,
                    'margin_selective_error':float((~good[orders['margin'][:n]]).mean()) if n else None,
                    'note':'Descriptive rank truncation to cosine accepted count; source-ID tie break, no replacement threshold.'}
            record={'job_id':j['id'],'job_sha256':digest(j),'task':j['task'],'seed':j['seed'],'cohort':name,'thresholds':t['thresholds'],
                'methods':methods,'matched_coverage':matched,'predictions':paired}
            write_new(out/(j['id']+'-'+name+'.json'),record);groups[j['task']+'/'+name].append((rows,good,masks,record))
            samples=[]
            for thresholds in sample_thresholds:
                a=scores['cosine']>=thresholds['cosine'];b=scores['margin']>=thresholds['margin']
                samples.append(float((b.astype(float)-a).mean()) if ood else float((good&b).mean()-(good&a).mean()))
            sensitivity[j['task']+'/'+name].append(samples)
    summaries={}
    for key,values in groups.items():
        # definitions are sorted by seed, preserving pairing.
        rows=values[0][0];ood=key.split('/')[1].startswith('ood');effects={}
        statrows=get_rows('hwu64','id') if key=='hwu64/typo' else rows
        for field in (['false_acceptance'] if ood else ['useful','accepted_wrong','coverage']):
            vv={}
            for k in SPEC['scores']:
                vv[k]=np.asarray([mask[k] if field in ['false_acceptance','coverage'] else (good&mask[k]) if field=='useful' else (~good&mask[k]) for _,good,mask,_ in values],dtype=float)
            effects[field]=paired_effect(statrows,vv['cosine'],vv['margin'])
        metrics={k:{field:float(np.mean([v[3]['methods'][k][field] for v in values])) for field in (['false_acceptance'] if ood else ['accuracy','coverage','useful_fraction','wrong_accepted_fraction','selective_error','aurc'])} for k in SPEC['scores']}
        ss=np.mean(np.asarray(sensitivity[key]),axis=0)
        summaries[key]={'n':len(rows),'methods':metrics,'effects':effects,'seed_metrics':[v[3] | {'predictions':None} for v in values],
            'calibration_group_resampling_sensitivity':{'percentiles_025_50_975':np.quantile(ss,[.025,.5,.975]).tolist(),
              'metric':'false_acceptance' if ood else 'useful_fraction','resamples':SPEC['calibration_resamples'],
              'note':'Paired group calibration resamples only, conditional on fixed inspected cases and models; not fresh confidence guarantees.'}}
    write_new(ROOT/'summary.json',{'freeze_sha256':digest(f),'thresholds_sha256':digest(sealed),'spec':SPEC,'cohorts':summaries,
        'result_files':{p.name:sha(p) for p in sorted(out.glob('*.json'))},'no_promotion':True,'classification_unchanged':True})
    print(json.dumps({k:{'cosine':v['methods']['cosine'],'margin':v['methods']['margin']} for k,v in summaries.items()},indent=2))


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('stage',choices=['prepare','calibrate','evaluate']);args=p.parse_args()
    with threadpool_limits(limits=1):{'prepare':prepare,'calibrate':calibrate,'evaluate':evaluate}[args.stage]()
