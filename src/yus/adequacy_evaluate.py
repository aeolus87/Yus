"""Explicit post-selection calibration and final-evaluation stages for adequacy v1."""
import argparse
import gc
import hashlib
import json
import time
from pathlib import Path

from .adequacy import PROTOCOL,base_artifact,restore,load,Cache,encode,implementation_digest
from .adequacy_data import partition,canonical
from .benchmark import digest,write_new
from .familiarity import familiarity

ROOT=Path('benchmarks/runs/adequacy-v1')


def unit(x):
    import numpy as np
    norms=np.linalg.norm(x,axis=1,keepdims=True)
    if not np.isfinite(x).all() or (norms<=0).any():raise ValueError('Invalid feature norms')
    return x/norms


def logits(x,head):
    import numpy as np
    return x@np.asarray(head['coefficients']).T+np.asarray(head['intercept'])


def normalized_scores(query,reference):
    from threadpoolctl import threadpool_limits
    with threadpool_limits(limits=1):return familiarity(unit(query),unit(reference))


def job_model(job,device):
    if job['weights'] is None:return load(base_artifact(),device)
    p=Path(job['weights'])
    if hashlib.sha256(p.read_bytes()).hexdigest()!=job['weights_sha256']:raise ValueError('Checkpoint changed')
    return restore(p,device)


def jobs_seal():
    from .adequacy_selection_audit import audit
    selection_audit=audit(ROOT)
    choices=json.loads((ROOT/'choices-sealed.json').read_text())
    frozen=json.loads(Path('benchmarks/models/adequacy-v1-protocol.json').read_text())
    if digest(json.loads((ROOT/'protocol.json').read_text()))!=choices['protocol_sha256'] or frozen!=json.loads((ROOT/'protocol.json').read_text()):
        raise ValueError('Training protocol differs')
    if implementation_digest()!=frozen['implementation_sha256']:raise ValueError('Training implementation changed')
    jobs=[]
    for task in PROTOCOL['tasks']:
        p=ROOT/task
        baseline=json.loads((p/'frozen-probe.json').read_text())
        jobs.append({'id':task+'-frozen','task':task,'objective':'frozen','seed':None,'step':0,
            'tags':['baseline'],'weights':None,'weights_sha256':None,
            'probe':baseline,'probe_sha256':digest(baseline),'native':None})
        for objective in PROTOCOL['objectives']:
            selected=choices['tasks'][task][objective]['selected_step']
            for seed in PROTOCOL['seeds']:
                for step in sorted({200,1600,selected}):
                    path=p/f'{objective}-{seed}'/f'step-{step}'
                    probe=json.loads((path/'probe.json').read_text());native=json.loads((path/'native.json').read_text())
                    metadata=json.loads((path/'selection.json').read_text())
                    if digest(probe)!=metadata['probe_sha256'] or digest(native)!=metadata['native_sha256']:
                        raise ValueError('Selected head changed')
                    if hashlib.sha256((path/'encoder.safetensors').read_bytes()).hexdigest()!=metadata['encoder_sha256']:
                        raise ValueError('Selected weights changed')
                    jobs.append({'id':f'{task}-{objective}-{seed}-{step}','task':task,'objective':objective,
                        'seed':seed,'step':step,'tags':(['selected'] if step==selected else [])+(['endpoint'] if step in [200,1600] else []),
                        'weights':str(path/'encoder.safetensors'),'weights_sha256':metadata['encoder_sha256'],
                        'probe':probe,'probe_sha256':digest(probe),'native':native if objective!='supcon' else None})
    lexical={}
    for task in PROTOCOL['tasks']:
        p=Path('benchmarks/runs/adequacy-v1-lexical')/task
        lexical[task]={'model_sha256':hashlib.sha256((p/'model.json').read_bytes()).hexdigest(),
            'weights_sha256':hashlib.sha256((p/'weights.npz').read_bytes()).hexdigest(),
            'replay_sha256':hashlib.sha256((p/'replay.json').read_bytes()).hexdigest()}
        replay=json.loads((p/'replay.json').read_text())
        for split in ['fit','selection']:
            expected=len(partition(PROTOCOL['data_root'],task,split))
            if replay[split]['n']!=expected or replay[split]['max_abs_score_difference']>1e-8:
                raise ValueError('Lexical development replay failed')
    result={'choices_sha256':digest(choices),'challenger':choices['challenger'],'jobs':jobs,'lexical':lexical,
            'training_implementation_sha256':implementation_digest(),'selection_audit_sha256':digest(selection_audit),
            'verification_notes_sha256':hashlib.sha256(Path('benchmarks/ADEQUACY_V1_VERIFICATION.md').read_bytes()).hexdigest(),
            'text_overlap_audit_sha256':hashlib.sha256(Path('benchmarks/runs/adequacy-v1-lexical/near-duplicate-audit.json').read_bytes()).hexdigest(),
            'evaluators_sha256':evaluation_code_hash(),'calibration_opened':False,'lockboxes_opened':False}
    write_new(ROOT/'evaluation-jobs-sealed.json',result)
    print(json.dumps({'jobs_sealed':len(jobs),'challenger':choices['challenger']}),flush=True)


def evaluation_code_hash():
    names=['adequacy_evaluate.py','adequacy_audit.py','adequacy_timing.py','adequacy_support.py','adequacy_selection_audit.py']
    return digest({name:hashlib.sha256((Path(__file__).parent/name).read_bytes()).hexdigest() for name in names})


def job_record():
    r=json.loads((ROOT/'evaluation-jobs-sealed.json').read_text())
    if r['evaluators_sha256']!=evaluation_code_hash():raise ValueError('Final evaluation implementation changed after seal')
    if r['training_implementation_sha256']!=implementation_digest():raise ValueError('Training implementation changed after seal')
    if r['choices_sha256']!=digest(json.loads((ROOT/'choices-sealed.json').read_text())):raise ValueError('Choices changed')
    if r['selection_audit_sha256']!=digest(json.loads((ROOT/'selection-audit.json').read_text())):raise ValueError('Selection audit changed')
    if r['verification_notes_sha256']!=hashlib.sha256(Path('benchmarks/ADEQUACY_V1_VERIFICATION.md').read_bytes()).hexdigest():raise ValueError('Verification notes changed')
    if r['text_overlap_audit_sha256']!=hashlib.sha256(Path('benchmarks/runs/adequacy-v1-lexical/near-duplicate-audit.json').read_bytes()).hexdigest():raise ValueError('Text overlap audit changed')
    return r


def calibrate():
    import numpy as np
    import torch
    r=job_record();device=json.loads((ROOT/'choices-sealed.json').read_text())['device']
    out=ROOT/'calibration';out.mkdir(exist_ok=False)
    records=[]
    for job in r['jobs']:
        task=job['task'];fit=partition(PROTOCOL['data_root'],task,'fit');cal=partition(PROTOCOL['data_root'],task,'calibration')
        model=job_model(job,device)
        x=encode(model,Cache(model,task,fit),device);xc=encode(model,Cache(model,task,cal),device)
        scores=normalized_scores(xc,x);threshold=float(np.quantile(scores,.05,method='lower'))
        path=out/job['id'];path.mkdir()
        np.savez_compressed(path/'features.npz',fit=x,calibration=xc,scores=scores)
        result={'job_id':job['id'],'threshold':threshold,'quantile':.05,'quantile_method':'lower',
            'fit_rows_sha256':digest(fit),'calibration_rows_sha256':digest(cal),'fit_n':len(fit),'calibration_n':len(cal),
            'calibration_accepted':int((scores>=threshold).sum()),'job_sha256':digest(job),
            'features_sha256':hashlib.sha256((path/'features.npz').read_bytes()).hexdigest(),
            'rows':[{'id':row['id'],'text_sha256':digest(row['text']),'score':float(s)} for row,s in zip(cal,scores)]}
        write_new(path/'record.json',result);records.append(result)
        print(json.dumps({'calibrated':job['id'],'accepted':result['calibration_accepted'],'n':len(cal)}),flush=True)
        del model,x,xc;gc.collect()
        if device=='mps':torch.mps.empty_cache()
    # Bind all calibration state before any final test inference.
    write_new(ROOT/'calibration-sealed.json',{'evaluation_jobs_sha256':digest(r),'records':records,
        'lockboxes_opened':False,'no_ood_labels_used':True})


def evaluate_arrays(rows,x,fit,job,threshold):
    import numpy as np
    scores=normalized_scores(x,fit);z=logits(x,job['probe']);choice=z.argmax(axis=1)
    native_z=logits(x,job['native']) if job['native'] else None
    native_choice=native_z.argmax(axis=1) if native_z is not None else None
    classes=job['probe']['classes'];accepted=scores>=threshold
    known=np.array([row['category'] in classes for row in rows])
    correct=np.array([classes[int(i)]==row['category'] for i,row in zip(choice,rows)])
    native_correct=np.array([classes[int(i)]==row['category'] for i,row in zip(native_choice,rows)]) if native_choice is not None else None
    predictions=[{'id':row['id'],'text_sha256':digest(row['text']),'group_sha256':digest(canonical(row['text'])),
        'gold':row['category'],'choice':classes[int(j)],'familiarity':float(s),'accepted':bool(a),
        'native_choice':classes[int(native_choice[i])] if native_choice is not None else None}
        for i,(row,j,s,a) in enumerate(zip(rows,choice,scores,accepted))]
    metrics={'n':len(rows),'known_n':int(known.sum()),'accepted':int(accepted.sum()),
        'correct':int(correct.sum()),'correct_accepted':int((correct&accepted).sum()),
        'known_correct':int(correct[known].sum()),'known_accepted':int(accepted[known].sum()),
        'unknown_accepted':int(accepted[~known].sum()),'native_correct':int(native_correct.sum()) if native_correct is not None else None,
        'native_correct_accepted':int((native_correct&accepted).sum()) if native_correct is not None else None}
    return {'logits':z,'native_logits':native_z,'scores':scores},predictions,metrics


def final_evaluation():
    import numpy as np
    import torch
    r=job_record();sealed=json.loads((ROOT/'calibration-sealed.json').read_text())
    if sealed['evaluation_jobs_sha256']!=digest(r):raise ValueError('Calibration jobs changed')
    device=json.loads((ROOT/'choices-sealed.json').read_text())['device']
    out=ROOT/'final';out.mkdir(exist_ok=False);records=[]
    for job in r['jobs']:
        task=job['task'];path=out/job['id'];path.mkdir()
        fit=partition(PROTOCOL['data_root'],task,'fit');cal=partition(PROTOCOL['data_root'],task,'calibration')
        rows=partition(PROTOCOL['data_root'],task,'lockbox')
        if task=='clinc150':rows+=partition(PROTOCOL['data_root'],task,'ood_lockbox')
        calibration=next(v for v in sealed['records'] if v['job_id']==job['id'])
        cp=ROOT/'calibration'/job['id']/'features.npz'
        if calibration['job_sha256']!=digest(job) or hashlib.sha256(cp.read_bytes()).hexdigest()!=calibration['features_sha256']:
            raise ValueError('Calibration state changed')
        with np.load(cp,allow_pickle=False) as cached:
            xf=cached['fit'].copy();xc=cached['calibration'].copy();cs=cached['scores'].copy()
        model=job_model(job,device);x=encode(model,Cache(model,task,rows),device)
        arrays,predictions,metrics=evaluate_arrays(rows,x,xf,job,calibration['threshold'])
        np.savez_compressed(path/'scores.npz',logits=arrays['logits'],scores=arrays['scores'],
                            native_logits=arrays['native_logits'] if arrays['native_logits'] is not None else np.empty((0,0)))
        del model;gc.collect()
        if device=='mps':torch.mps.empty_cache()
        # Independent reconstruction path, with full numerical score replay, not only choices.
        replay=job_model(job,device)
        xfr=encode(replay,Cache(replay,task,fit),device);xcr=encode(replay,Cache(replay,task,cal),device)
        xr=encode(replay,Cache(replay,task,rows),device)
        if not np.allclose(xfr,xf,rtol=0,atol=1e-5) or not np.allclose(xcr,xc,rtol=0,atol=1e-5):
            raise ValueError('Raw fitting or calibration feature replay differs')
        sr=normalized_scores(xcr,xfr)
        if not np.allclose(sr,cs,rtol=0,atol=1e-5):raise ValueError('Calibration score replay differs')
        if abs(float(np.quantile(sr,.05,method='lower'))-calibration['threshold'])>1e-5:raise ValueError('Threshold replay differs')
        ar,pr,mr=evaluate_arrays(rows,xr,xfr,job,calibration['threshold'])
        for name in ['logits','scores','native_logits']:
            if arrays[name] is not None and not np.allclose(arrays[name],ar[name],rtol=0,atol=1e-4 if 'logits' in name else 1e-5):
                raise ValueError('Final numeric replay differs: '+name)
        if metrics!=mr or [(v['choice'],v['native_choice'],v['accepted']) for v in predictions]!=[(v['choice'],v['native_choice'],v['accepted']) for v in pr]:
            raise ValueError('Final discrete replay differs')
        result={'job':job,'calibration':calibration,'metrics':metrics,'predictions':predictions,
            'scores_sha256':hashlib.sha256((path/'scores.npz').read_bytes()).hexdigest(),
            'replay':{'fit_n':len(fit),'calibration_n':len(cal),'final_n':len(rows),'raw_feature_atol':1e-5,'logit_atol':1e-4,'cosine_atol':1e-5}}
        write_new(path/'result.json',result);records.append({'job_id':job['id'],'metrics':metrics,'result_sha256':digest(result)})
        print(json.dumps({'evaluated':job['id'],'metrics':metrics}),flush=True)
        del replay,xf,xc,x,xfr,xcr,xr;gc.collect()
        if device=='mps':torch.mps.empty_cache()
    write_new(ROOT/'final-complete.json',{'calibration_sealed_sha256':digest(sealed),'results':records})


def lexical_final():
    import numpy as np
    from .adequacy_support import reconstruct
    sealed=job_record()
    if not (ROOT/'final-complete.json').exists():raise ValueError('Neural final evaluation not complete')
    out=ROOT/'lexical-final';out.mkdir(exist_ok=False)
    for task in PROTOCOL['tasks']:
        p=Path('benchmarks/runs/adequacy-v1-lexical')/task
        for name,key in [('model.json','model_sha256'),('weights.npz','weights_sha256')]:
            if hashlib.sha256((p/name).read_bytes()).hexdigest()!=sealed['lexical'][task][key]:raise ValueError('Lexical model changed')
        v,(w,b),metadata=reconstruct(task,p)
        rows=partition(PROTOCOL['data_root'],task,'lockbox')
        x=v.transform([r['text'] for r in rows]);scores=np.asarray(x@w.T+b);ix=scores.argmax(axis=1)
        predictions=[{'id':r['id'],'gold':r['category'],'text_sha256':digest(r['text']),
                      'choice':metadata['classes'][int(i)]} for r,i in zip(rows,ix)]
        # Rebuild vocabulary/IDF and numeric model independently before accepting final lexical scores.
        vr,(wr,br),mr=reconstruct(task,p)
        replay=np.asarray(vr.transform([r['text'] for r in rows])@wr.T+br)
        if not np.allclose(scores,replay,rtol=0,atol=1e-8) or not np.array_equal(scores.argmax(axis=1),replay.argmax(axis=1)):
            raise ValueError('Lexical final replay differs')
        scorepath=out/(task+'-scores.npz');np.savez_compressed(scorepath,scores=scores)
        write_new(out/(task+'.json'),{'model':metadata,'n':len(rows),
            'correct':sum(r['gold']==r['choice'] for r in predictions),'predictions':predictions,
            'scores_sha256':hashlib.sha256(scorepath.read_bytes()).hexdigest(),'replay_atol':1e-8,
            'sealed_model':sealed['lexical'][task]})


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('stage',choices=['seal','calibrate','evaluate','lexical']);a=p.parse_args()
    {'seal':jobs_seal,'calibrate':calibrate,'evaluate':final_evaluation,'lexical':lexical_final}[a.stage]()
