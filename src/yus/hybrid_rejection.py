"""Rejection-only supplement on previously unused CLINC OOS source splits."""
import argparse
import gc
import hashlib
import json
import urllib.request
from pathlib import Path

from .adequacy import Cache, encode
from .adequacy_data import canonical
from .adequacy_audit import paired_effect
from .adequacy_evaluate import ROOT as OLD,job_record,job_model,evaluate_arrays
from .benchmark import digest,write_new

ROOT=Path('benchmarks/runs/hybrid-rejection-v1')
FREEZE=Path('benchmarks/models/hybrid-rejection-v1-freeze.json')
SOURCE='https://raw.githubusercontent.com/clinc/oos-eval/828f8093932c8fe6ca7936c3d2e52903b1c523de/data/data_full.json'
SOURCE_SHA='36923c3705a59e08fe9c3883d8bc2dd966ef93e22cb78ac41171782a698d56e0'

def read(p):return json.loads(Path(p).read_text())
def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()

def prepare():
    ROOT.mkdir(parents=True,exist_ok=False)
    blob=urllib.request.urlopen(SOURCE,timeout=60).read()
    if hashlib.sha256(blob).hexdigest()!=SOURCE_SHA:raise ValueError('Source changed')
    full=json.loads(blob);forbidden={canonical(t) for split in ['train','val','test','oos_test'] for t,_ in full[split]}
    candidates=[{'id':f'clinc150-{split}-{i:05d}','text':t,'category':'oos'} for split in ['oos_train','oos_val'] for i,(t,label) in enumerate(full[split]) if label=='oos']
    seen=set();rr=[];excluded=[]
    for r in candidates:
        text=canonical(r['text'])
        reason='overlaps prior CLINC material' if text in forbidden else 'duplicate candidate' if text in seen else None
        if reason:excluded.append({'id':r['id'],'text_sha256':digest(r['text']),'reason':reason})
        else:rr.append(r);seen.add(text)
    write_new(ROOT/'rows.json',rr)
    jobs=job_record();selected=[j for j in jobs['jobs'] if j['task']=='clinc150' and j['objective'] in ['supcon','hybrid'] and 'selected' in j['tags']]
    if len(selected)!=6:raise ValueError('Six jobs required')
    write_new(ROOT/'manifest.json',{'source':SOURCE,'source_sha256':SOURCE_SHA,'license':'CC BY 3.0, Larson et al. 2019',
      'n':len(rr),'candidate_n':len(candidates),'excluded':excluded,'rows_sha256':digest(rr),
      'members':[{'id':r['id'],'text_sha256':digest(r['text']),'group_sha256':digest(canonical(r['text']))} for r in rr],
      'jobs':selected,'original_jobs_sha256':digest(jobs),'calibration_seal_sha256':digest(read(OLD/'calibration-sealed.json')),
      'scope':'Previously unused named OOS source splits; rejection only, no accuracy or broad OOS guarantee. Public pretraining unknown.'})
    print(json.dumps({'candidate_n':len(candidates),'n':len(rr),'excluded_n':len(excluded)}))


def run():
    import numpy as np
    import torch
    f=read(FREEZE);m=read(ROOT/'manifest.json');rr=read(ROOT/'rows.json')
    if f['implementation_sha256']!=sha(__file__) or f['manifest_sha256']!=digest(m) or m['rows_sha256']!=digest(rr):raise ValueError('Freeze/source changed')
    if m['original_jobs_sha256']!=digest(job_record()) or m['calibration_seal_sha256']!=digest(read(OLD/'calibration-sealed.json')):raise ValueError('Prior jobs/calibration changed')
    cal=read(OLD/'calibration-sealed.json');results=[];out=ROOT/'final';out.mkdir(exist_ok=False)
    for job in m['jobs']:
        cr=next(r for r in cal['records'] if r['job_id']==job['id']);p=OLD/'calibration'/job['id']/'features.npz'
        if cr['job_sha256']!=digest(job) or sha(p)!=cr['features_sha256']:raise ValueError('Calibration artifacts changed')
        with np.load(p,allow_pickle=False) as v:reference=v['fit'].copy()
        model=job_model(job,'mps');x=encode(model,Cache(model,'clinc150',rr),'mps')
        arrays,pred,metrics=evaluate_arrays(rr,x,reference,job,cr['threshold'])
        del model;gc.collect();torch.mps.empty_cache()
        replay=job_model(job,'mps');xr=encode(replay,Cache(replay,'clinc150',rr),'mps')
        ar,pr,mr=evaluate_arrays(rr,xr,reference,job,cr['threshold'])
        if not np.allclose(x,xr,rtol=0,atol=1e-5):raise ValueError('Feature replay differs')
        for k in ['logits','scores']:
            if not np.allclose(arrays[k],ar[k],rtol=0,atol=1e-4 if k=='logits' else 1e-5):raise ValueError('Score replay differs')
        if metrics!=mr or [(p['choice'],p['accepted']) for p in pred]!=[(p['choice'],p['accepted']) for p in pr]:raise ValueError('Decision replay differs')
        sp=out/(job['id']+'.npz');np.savez_compressed(sp,features=x,logits=arrays['logits'],scores=arrays['scores'])
        record={'job_id':job['id'],'objective':job['objective'],'seed':job['seed'],'job_sha256':digest(job),'threshold':cr['threshold'],'metrics':metrics,'predictions':pred,'scores_sha256':sha(sp),'full_replay_passed':True}
        write_new(out/(job['id']+'.json'),record);results.append(record)
        print(json.dumps({'job':job['id'],'accepted':metrics['unknown_accepted'],'n':len(rr)}),flush=True)
        del replay,x,xr,reference;gc.collect();torch.mps.empty_cache()
    import statistics
    vectors={k:np.asarray([[int(p['accepted']) for p in r['predictions']] for r in sorted(results,key=lambda r:r['seed']) if r['objective']==k]) for k in ['supcon','hybrid']}
    write_new(ROOT/'summary.json',{'freeze_sha256':digest(f),'n':len(rr),
      'paired_false_acceptance_effect':paired_effect(rr,vectors['supcon'],vectors['hybrid']),
      'source_subsets':{split:{k:float(v[:,[i for i,row in enumerate(rr) if row['id'].startswith('clinc150-'+split+'-')]].mean()) for k,v in vectors.items()} for split in ['oos_train','oos_val']},
      'mean_ood_false_acceptance':{k:statistics.mean(r['metrics']['unknown_accepted']/len(rr) for r in results if r['objective']==k) for k in ['supcon','hybrid']},
      'seed_accepted_counts':{k:[r['metrics']['unknown_accepted'] for r in sorted(results,key=lambda r:r['seed']) if r['objective']==k] for k in ['supcon','hybrid']},
      'note':'Rejection-only small public cohort, no threshold tuning, no new ID accuracy evidence; no multiplicity-adjusted confirmation.',
      'result_sha256':{r['job_id']:digest(r) for r in results}})


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('stage',choices=['prepare','run']);args=p.parse_args();{'prepare':prepare,'run':run}[args.stage]()
