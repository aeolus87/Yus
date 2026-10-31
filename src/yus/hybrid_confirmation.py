"""Frozen new-task hybrid/SupCon recipe recurrence, with explicit stage seals."""
import argparse
import gc
import hashlib
import json
import random
import re
import statistics
import urllib.request
from collections import Counter, defaultdict
from pathlib import Path

from . import adequacy as a
from .adequacy_data import canonical
from .adequacy_evaluate import evaluate_arrays, normalized_scores, logits
from .adequacy_audit import paired_effect
from .benchmark import digest, write_new

ROOT=Path('benchmarks/runs/hybrid-confirmation-v1')
FREEZE=Path('benchmarks/models/hybrid-confirmation-v1-freeze.json')
REV='fa9553312b1dba54b1be0aae2d30b13171f898e5'
SPEC={'task':'hwu64','objectives':['supcon','hybrid'],'seeds':[87,137,2026],
      'lr':2e-5,'steps':1600,'probe_C_grid':[.1,1,10,100],
      'validation_split_salt':'yus-hybrid-confirmation-v1','device':'mps',
      'primary_gain':.0075,'bootstrap_samples':2000,'bootstrap_seed':20261101,
      'typo_seed':20261102,'typo_rule':'One internal adjacent unequal letter transposition in one ASCII word of >=4 letters; hash-seeded per source ID; unchanged if ineligible',
      'source_revision':REV,'selection':'Fixed LR/steps; only probe C selected on selection rows, lower C wins ties',
      'threshold':'Calibration cosine lower .05 quantile, method=lower; no OOS threshold tuning',
      'scope':'New task recipe recurrence; separately trained heads, not zero-shot checkpoint transfer',
      'no_ood_claim':'HWU64 has no explicit OOS set; no OOS performance conclusion permitted'}


def typo(row):
    text=row['text'];positions=[]
    for match in re.finditer(r'[A-Za-z]{4,}',text):
        positions.extend(i for i in range(match.start()+1,match.end()-2) if text[i]!=text[i+1])
    if positions:
        rng=random.Random(str(SPEC['typo_seed'])+'|'+row['id']);i=rng.choice(positions)
        text=text[:i]+text[i+1]+text[i]+text[i+2:]
    return dict(row,id=row['id']+'-typo',text=text,parent_id=row['id'],changed=bool(positions))


def read(p):return json.loads(Path(p).read_text())
def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def rows(split):return read(ROOT/'data'/(split+'.json'))
def code_hash():
    names=['hybrid_confirmation.py','adequacy.py','adequacy_data.py','adequacy_evaluate.py','adequacy_audit.py',
           'contrastive.py','benchmark.py','models.py','challenge.py','train_linear.py','familiarity.py']
    return digest({n:sha(Path(__file__).parent/n) for n in names})


def prepare():
    out=ROOT/'data';out.mkdir(parents=True,exist_ok=False)
    raw={};parts={}
    for split in ['train','valid','test']:
        fields={}
        for field in ['seq.in','label']:
            url=f'https://raw.githubusercontent.com/jianguoz/Few-Shot-Intent-Detection/{REV}/Datasets/HWU64/{split}/{field}'
            blob=urllib.request.urlopen(url,timeout=60).read()
            raw[f'{split}/{field}']={'url':url,'sha256':hashlib.sha256(blob).hexdigest()}
            fields[field]=blob.decode().splitlines()
        if len(fields['seq.in'])!=len(fields['label']):raise ValueError('Unpaired source')
        parts[split]=[{'id':f'hwu64-{split}-{i:05d}','text':t,'category':c}
                      for i,(t,c) in enumerate(zip(fields['seq.in'],fields['label']))]
    # Preserve held-out test, including any label conflicts. Remove conflicts from development only.
    labels=defaultdict(set)
    for r in parts['train']+parts['valid']:labels[canonical(r['text'])].add(r['category'])
    bad={t for t,v in labels.items() if len(v)>1}
    held={canonical(r['text']) for r in parts['test']}
    valid=[r for r in parts['valid'] if canonical(r['text']) not in held|bad]
    forbidden=held|bad|{canonical(r['text']) for r in valid}
    fit=[r for r in parts['train'] if canonical(r['text']) not in forbidden]
    def fraction(r):return int(hashlib.sha256((SPEC['validation_split_salt']+'|'+canonical(r['text'])).encode()).hexdigest()[:16],16)/2**64
    partitions={'fit':fit,'selection':[r for r in valid if fraction(r)<.5],
                'calibration':[r for r in valid if fraction(r)>=.5],'test':parts['test']}
    classes=sorted({r['category'] for r in fit})
    if len(classes)!=64:raise ValueError('Class count differs')
    for split,rr in partitions.items():
        if split in ['fit','selection','test'] and {r['category'] for r in rr}!=set(classes):raise ValueError('Class coverage: '+split)
        if split=='fit' and min(Counter(r['category'] for r in rr).values())<2:raise ValueError('Insufficient pairs')
        write_new(out/(split+'.json'),rr)
    for i,left in enumerate(partitions):
        for right in list(partitions)[i+1:]:
            if {canonical(r['text']) for r in partitions[left]}&{canonical(r['text']) for r in partitions[right]}:raise ValueError('Partition overlap')
    manifest={'sources':raw,'classes':classes,'license':'CC BY 4.0, original NLU-Evaluation-Data authors',
       'license_url':'https://github.com/xliuhw/NLU-Evaluation-Data/blob/f6071b496b17d71e6eb43f543af0707f4ff30557/LICENSE',
       'distribution':'Few-Shot-Intent-Detection distributed train/valid/test, not claimed original-author official protocol',
       'conflicting_development_groups':len(bad),'removed_train':len(parts['train'])-len(fit),'removed_valid':len(parts['valid'])-len(valid),
       'splits':{s:{'n':len(rr),'sha256':digest(rr),'missing_classes':sorted(set(classes)-{r['category'] for r in rr}),'class_counts':dict(Counter(r['category'] for r in rr)),
          'members':[{'id':r['id'],'text_sha256':digest(r['text']),'group_sha256':digest(canonical(r['text'])),'label_sha256':digest(r['category'])} for r in rr]} for s,rr in partitions.items()}}
    write_new(ROOT/'manifest.json',manifest)
    write_new('benchmarks/hybrid-confirmation-v1-data-manifest.json',manifest)
    print(json.dumps({s:len(rr) for s,rr in partitions.items()}),flush=True)


def check():
    f=read(FREEZE)
    if f['brief_sha256']!=sha('benchmarks/HYBRID_CONFIRMATION_V1_BRIEF.md'):raise ValueError('Brief changed')
    if f['spec']!=SPEC or f['implementation_sha256']!=code_hash():raise ValueError('Implementation/spec changed')
    m=read(ROOT/'manifest.json')
    if digest(m)!=f['manifest_sha256'] or m!=read('benchmarks/hybrid-confirmation-v1-data-manifest.json'):raise ValueError('Manifest changed')
    return f


def checked_rows(split):
    rr=rows(split)
    if digest(rr)!=read(ROOT/'manifest.json')['splits'][split]['sha256']:raise ValueError('Data changed')
    return rr


def train():
    f=check();fit=checked_rows('fit');dev=checked_rows('selection');classes=read(ROOT/'manifest.json')['classes']
    old=a.base_artifact();model=a.load(old,'mps')
    x=a.encode(model,a.Cache(model,'hwu64',fit),'mps')
    warm=a.warm_head(x,[r['category'] for r in fit],classes)
    write_new(ROOT/'warm.json',warm);del model,x;gc.collect()
    import torch
    torch.mps.empty_cache()
    write_new(ROOT/'smoke.json',a.smoke(old,'hwu64',fit,warm,'mps'))
    jobs=[]
    for i,seed in enumerate(SPEC['seeds']):
        order=SPEC['objectives'][i%2:]+SPEC['objectives'][:i%2]
        for kind in order:
            path=ROOT/f'{kind}-{seed}'
            a.trajectory(old,'hwu64',fit,dev,classes,warm,kind,seed,SPEC['lr'],[SPEC['steps']],path,'mps')
            cp=path/f"step-{SPEC['steps']}";head=read(cp/'probe.json')
            jobs.append({'id':f'hwu64-{kind}-{seed}','task':'hwu64','objective':kind,'seed':seed,
                 'weights':str(cp/'encoder.safetensors'),'weights_sha256':sha(cp/'encoder.safetensors'),
                 'probe':head,'probe_sha256':digest(head),'native':None})
    write_new(ROOT/'choices-sealed.json',{'freeze_sha256':digest(f),'jobs':jobs,'calibration_opened':False,'test_opened':False,
        'note':'Inner trajectory metadata describes reused adequacy primitives; this freeze governs fixed LR/step and this data.'})


def choices():
    f=check();c=read(ROOT/'choices-sealed.json')
    if c['freeze_sha256']!=digest(f):raise ValueError('Choice freeze differs')
    expected={(k,s) for k in SPEC['objectives'] for s in SPEC['seeds']}
    if {(j['objective'],j['seed']) for j in c['jobs']}!=expected or len(c['jobs'])!=6:raise ValueError('Job coverage')
    for j in c['jobs']:
        if sha(j['weights'])!=j['weights_sha256'] or digest(j['probe'])!=j['probe_sha256']:raise ValueError('Model changed')
    return c


def calibrate():
    import numpy as np
    import torch
    c=choices();fit=checked_rows('fit');cal=checked_rows('calibration');records=[]
    out=ROOT/'calibration';out.mkdir(exist_ok=False)
    for j in c['jobs']:
        model=a.restore(j['weights'],'mps');xf=a.encode(model,a.Cache(model,'hwu64',fit),'mps');xc=a.encode(model,a.Cache(model,'hwu64',cal),'mps')
        scores=normalized_scores(xc,xf);p=out/(j['id']+'.npz');np.savez_compressed(p,fit=xf,calibration=xc,scores=scores)
        records.append({'job_id':j['id'],'job_sha256':digest(j),'threshold':float(np.quantile(scores,.05,method='lower')),'features_sha256':sha(p)})
        del model,xf,xc;gc.collect();torch.mps.empty_cache()
    write_new(ROOT/'calibration-sealed.json',{'choices_sha256':digest(c),'records':records,'test_opened':False})


def evaluate():
    import numpy as np
    import torch
    c=choices();sealed=read(ROOT/'calibration-sealed.json')
    if sealed['choices_sha256']!=digest(c):raise ValueError('Calibration choices changed')
    fit=checked_rows('fit');cal=checked_rows('calibration');clean=checked_rows('test');test=clean+[typo(r) for r in clean]
    out=ROOT/'final';out.mkdir(exist_ok=False);results=[];vectors=defaultdict(list);accepted=defaultdict(list)
    for j in sorted(c['jobs'],key=lambda j:(j['objective'],j['seed'])):
        cr=next(r for r in sealed['records'] if r['job_id']==j['id']);p=ROOT/'calibration'/(j['id']+'.npz')
        if cr['job_sha256']!=digest(j) or cr['features_sha256']!=sha(p):raise ValueError('Calibration state changed')
        with np.load(p,allow_pickle=False) as v:xf=v['fit'].copy();xc=v['calibration'].copy();cs=v['scores'].copy()
        model=a.restore(j['weights'],'mps');x=a.encode(model,a.Cache(model,'hwu64',test),'mps')
        arrays,pred,m=evaluate_arrays(test,x,xf,j,cr['threshold']);scorepath=out/(j['id']+'.npz')
        np.savez_compressed(scorepath,features=x,logits=arrays['logits'],scores=arrays['scores'])
        del model;gc.collect();torch.mps.empty_cache()
        replay=a.restore(j['weights'],'mps');xfr=a.encode(replay,a.Cache(replay,'hwu64',fit),'mps');xcr=a.encode(replay,a.Cache(replay,'hwu64',cal),'mps');xr=a.encode(replay,a.Cache(replay,'hwu64',test),'mps')
        ar,pr,mr=evaluate_arrays(test,xr,xfr,j,cr['threshold'])
        for xx,yy,tol in [(x,xr,1e-5),(xf,xfr,1e-5),(xc,xcr,1e-5),(cs,normalized_scores(xcr,xfr),1e-5),(arrays['logits'],ar['logits'],1e-4),(arrays['scores'],ar['scores'],1e-5)]:
            if not np.allclose(xx,yy,rtol=0,atol=tol):raise ValueError('Numeric replay differs')
        if abs(float(np.quantile(normalized_scores(xcr,xfr),.05,method='lower'))-cr['threshold'])>1e-5 or m!=mr or [(p['choice'],p['accepted']) for p in pred]!=[(p['choice'],p['accepted']) for p in pr]:raise ValueError('Discrete/threshold replay differs')
        record={'job':j,'calibration':cr,'metrics':m,'predictions':pred,'scores_sha256':sha(scorepath),'full_replay_passed':True}
        write_new(out/(j['id']+'.json'),record);results.append(record)
        vectors[j['objective']].append([int(p['choice']==p['gold']) for p in pred[:len(clean)]])
        accepted[j['objective']].append(sum(p['accepted'] and p['choice']==p['gold'] for p in pred[:len(clean)])/len(clean))
        print(json.dumps({'job':j['id'],'metrics':m}),flush=True)
        del replay,x,xf,xc,xfr,xcr,xr;gc.collect();torch.mps.empty_cache()
    effect=paired_effect(clean,np.asarray(vectors['supcon']),np.asarray(vectors['hybrid']))
    criteria={'gain_ge_075pp':effect['mean_difference']>=SPEC['primary_gain'],
       'interval_above_zero':effect['paired_group_bootstrap_95'][0]>0,'all_seed_gains_positive':all(x>0 for x in effect['seed_differences']),
       'correct_accepted_nonregression':statistics.mean(accepted['hybrid'])>=statistics.mean(accepted['supcon'])}
    write_new(ROOT/'summary.json',{'freeze_sha256':digest(check()),'choices_sha256':digest(c),'calibration_sha256':digest(sealed),
       'clean_n':len(clean),'typo_n':len(clean),'typo_changed_n':sum(typo(r)['changed'] for r in clean),
       'secondary_typos':{k:{'mean_accuracy':statistics.mean(sum(p['choice']==p['gold'] for p in r['predictions'][len(clean):])/len(clean) for r in results if r['job']['objective']==k),
       'mean_clean_correct_typo_wrong':statistics.mean(sum(p['choice']==p['gold'] and q['choice']!=q['gold'] for p,q in zip(r['predictions'][:len(clean)],r['predictions'][len(clean):]))/len(clean) for r in results if r['job']['objective']==k)} for k in SPEC['objectives']},
       'mean_accuracy':{k:float(np.asarray(v).mean()) for k,v in vectors.items()},'effect':effect,'criteria':criteria,'all_accuracy_gates_pass':all(criteria.values()),
       'correct_accepted':{k:statistics.mean(v) for k,v in accepted.items()},'results':[{'job_id':r['job']['id'],'sha256':digest(r)} for r in results],
       'limitations':['One new public task, pretrained exposure unknown; no broad generality claim.','No explicit HWU64 OOS evaluation.','No HWU64 latency measurement; existing-task timing supplement is separate.']})


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('stage',choices=['prepare','train','calibrate','evaluate']);args=p.parse_args()
    {'prepare':prepare,'train':train,'calibrate':calibrate,'evaluate':evaluate}[args.stage]()
