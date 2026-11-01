"""Single-attempt acceptance check for the actual public runtime router."""
import argparse
from dataclasses import asdict
import gc
import importlib.metadata
import json
import math
from pathlib import Path
import resource
import subprocess
import sys
import time

import numpy as np

from .runtime import Router, DecisionProfile, MODEL, REVISION, PREPROCESSING, normalize_options, decide_from_scores
from .benchmark import digest, write_new
from .projector_data import read, sha
from .adequacy_data import canonical

ROOT=Path('benchmarks/runs/runtime-options-v1')
FREEZE=Path('benchmarks/models/runtime-options-v1-freeze.json')
PROFILE=Path('benchmarks/models/runtime-options-v1-profile.json')
BRIEF=Path('benchmarks/RUNTIME_OPTIONS_V1_BRIEF.md')
DATA={p:Path(f'benchmarks/challenges/runtime-options-v1-{p}.json') for p in ['development','acceptance']}
SNAPSHOT=Path.home()/'.cache/huggingface/hub/models--sentence-transformers--all-MiniLM-L6-v2/snapshots'/REVISION
PROFILE_SCOPE='Experimental English commerce routing, 2–8 short caller actions; threshold fitted on AI-authored development only'
SPEC={'candidate':MODEL,'revision':REVISION,'preprocessing':PREPROCESSING,'device':'mps','dtype':'float32',
      'lexical':'TF-IDF word unigrams+bigrams, default lowercasing/L2; fit only current options+request, no corpus fit',
      'development':{'supported':20,'none':20},'acceptance':{'supported':80,'none':20},
      'calibration':'per backend, one threshold = nextafter(max development-none top score,+infinity); no grid or rescue',
      'gates':{'supported_forced_choice_correct_min':72,'supported_correct_accepted_min':68,
               'none_accepted_max':1,'cached_warm_p95_ms_max':20.,'parameter_bytes_max':100_000_000,
               'peak_process_rss_bytes_max':1_000_000_000,'no_worse_useful_count_than_lexical':True},
      'cached_timing':'100 acceptance decisions once each; prepare current options and synchronize before timer; query+validation+scoring+output included',
      'changed_options_timing':'20 supported development cases, cache cleared before each timed full decide call',
      'cold':'3 fresh processes, same first development case/profile; wall launch-to-exit and load+first decision separate',
      'fixtures':'all100 warmed reverse permutations and renamedIDs; first10dev cold reverse+rename; changedtext sameID vs clearedcache <=1e-5; actual overlength error',
      'score_budget_seconds':3600,'no_training':True,'no_post_acceptance_retuning':True,
      'scope':'AI-authored, independently AI-reviewed commerce acceptance prototype; no production/abstention guarantee or general decision accuracy'}


def code_hash():
    return digest({n:sha(Path(__file__).parent/n) for n in ['runtime.py','runtime_acceptance.py','models.py','__init__.py','cli.py','benchmark.py']})


def assets():
    names=['config.json','config_sentence_transformers.json','model.safetensors','modules.json','sentence_bert_config.json',
           'special_tokens_map.json','tokenizer.json','tokenizer_config.json','vocab.txt','1_Pooling/config.json']
    return {n:{'sha256':sha(SNAPSHOT/n),'bytes':(SNAPSHOT/n).stat().st_size} for n in names}


def source():
    data={p:read(path) for p,path in DATA.items()};seen=set()
    for p,d in data.items():
        cases=d['cases'];want=SPEC[p]
        if len(cases)!=sum(want.values()) or sum(c['gold'] is None for c in cases)!=want['none']:
            raise ValueError('Dataset counts differ')
        if len({c['id'] for c in cases})!=len(cases):raise ValueError('Duplicate case IDs')
        for c in cases:
            oo=normalize_options(c['options'])
            if c['gold'] is not None and c['gold'] not in {o.id for o in oo}:raise ValueError('Gold absent from options')
            if not c['request'].strip() or canonical(c['request']) in seen:raise ValueError('Empty/duplicate request across partitions')
            seen.add(canonical(c['request']))
    packet=read(ROOT/'blind-cases.json');mapping=read(ROOT/'blind-mapping.json');review=read(ROOT/'blind-review.json');seal=read(ROOT/'review-sealed.json')
    if (len(packet)!=140 or len(mapping)!=140 or len(review['judgments'])!=140 or len({x['opaque_id'] for x in packet})!=140
        or review['packet_sha256']!=digest(packet) or seal['packet_sha256']!=digest(packet)
        or seal['mapping_sha256']!=digest(mapping) or seal['review_sha256']!=sha(ROOT/'blind-review.json') or seal['disagreements']):
        raise ValueError('Review seal differs')
    byopaque={x['opaque_id']:x for x in mapping};judgments={x['opaque_id']:x for x in review['judgments']}
    if len(byopaque)!=140 or len(judgments)!=140 or set(byopaque)!=set(judgments) or {x['opaque_id'] for x in packet}!=set(byopaque):raise ValueError('Review ID coverage differs')
    covered=set()
    for x in packet:
        m=byopaque[x['opaque_id']];c=next(c for c in data[m['part']]['cases'] if c['id']==m['id']);covered.add((m['part'],m['id']))
        expected=None if c['gold'] is None else m['option_ids'][c['gold']]
        if (x['request']!=c['request'] or x['options']!=[{'id':m['option_ids'][o['id']],'text':o['text']} for o in c['options']]
            or expected!=m['expected'] or judgments[x['opaque_id']]['choice_id']!=expected
            or judgments[x['opaque_id']]['judgment']!=('none' if expected is None else 'select')):raise ValueError('Review/source targets differ')
    if covered!={(p,c['id']) for p,d in data.items() for c in d['cases']}:raise ValueError('Review partition coverage differs')
    return data,{'data':{str(p):sha(p) for p in DATA.values()},'review':digest(seal),
                 'contract':sha(ROOT/'contract.json'),'public_review':sha('benchmarks/runtime-options-v1-review-protocol.json')}


def token_audit(data):
    from transformers import AutoTokenizer
    t=AutoTokenizer.from_pretrained(SNAPSHOT,local_files_only=True)
    rows={};maximum={'request':0,'option':0}
    for part,d in data.items():
        rows[part]=[]
        for c in d['cases']:
            values=t([c['request']]+[o['text'] for o in c['options']],truncation=False)['input_ids']
            lengths=list(map(len,values));maximum['request']=max(maximum['request'],lengths[0]);maximum['option']=max(maximum['option'],*lengths[1:])
            if lengths[0]>128 or any(n>48 for n in lengths[1:]):raise ValueError('Dataset exceeds public token contract; no truncation')
            rows[part].append({'id':c['id'],'token_ids_sha256':digest(values),'lengths':lengths})
    return {'rows':rows,'maximum_tokens':maximum,'truncated':0}


def freeze():
    if FREEZE.exists() or (ROOT/'token-audit.json').exists():raise FileExistsError('Already frozen')
    data,binding=source();audit=token_audit(data);write_new(ROOT/'token-audit.json',audit)
    write_new(FREEZE,{'spec':SPEC,'source':binding,'assets':assets(),'code':code_hash(),'brief':sha(BRIEF),'tokens':digest(audit),
                     'packages':{n:importlib.metadata.version(n) for n in ['numpy','scikit-learn','sentence-transformers','transformers','torch']}})


def check():
    f=read(FREEZE);data,binding=source()
    if (f['spec']!=SPEC or f['source']!=binding or f['assets']!=assets() or f['code']!=code_hash() or f['brief']!=sha(BRIEF)
        or f['packages']!={n:importlib.metadata.version(n) for n in f['packages']}):raise ValueError('Freeze differs')
    audit=token_audit(data)
    if audit!=read(ROOT/'token-audit.json') or digest(audit)!=f['tokens']:raise ValueError('Token source differs')
    return f,data


def lexical_scores(c):
    from sklearn.feature_extraction.text import TfidfVectorizer
    texts=[o['text'] for o in c['options']]+[c['request']]
    x=TfidfVectorizer(ngram_range=(1,2),strip_accents='unicode').fit_transform(texts)
    return (x[:-1]@x[-1].T).toarray()[:,0].tolist()


def fit_threshold(cases,rows):
    if len(cases)!=len(rows) or [x['id'] for x in cases]!=[x['id'] for x in rows]:raise ValueError('Calibration rows mismatch')
    negatives=[r['top_score'] for c,r in zip(cases,rows,strict=True) if c['gold'] is None]
    if not negatives or not np.isfinite(negatives).all():raise ValueError('Invalid development-none scores')
    return float(np.nextafter(max(negatives),np.inf))


def metrics(cases,rows):
    if len(cases)!=len(rows) or [c['id'] for c in cases]!=[r['id'] for r in rows]:raise ValueError('Case/output coverage differs')
    supported=[(c,r) for c,r in zip(cases,rows,strict=True) if c['gold'] is not None]
    none=[(c,r) for c,r in zip(cases,rows,strict=True) if c['gold'] is None]
    return {'n':len(cases),'supported':len(supported),'none':len(none),
            'supported_forced_choice_correct':sum(not r.get('error') and r['forced_choice_id']==c['gold'] for c,r in supported),
            'supported_correct_accepted':sum(not r.get('error') and r['choice_id']==c['gold'] for c,r in supported),
            'supported_wrong_accepted':sum(not r.get('error') and r['choice_id'] is not None and r['choice_id']!=c['gold'] for c,r in supported),
            'supported_abstained':sum(not r.get('error') and r['choice_id'] is None for c,r in supported),
            'none_accepted':sum(not r.get('error') and r['choice_id'] is not None for c,r in none),
            'errors':sum(bool(r.get('error')) for r in rows)}


def guard(names):
    if list(ROOT.glob('*failed.json')) or any((ROOT/n).exists() for n in names):raise FileExistsError('Prior start/outcome/failure; no retry')


def remaining(deadline):
    value=deadline-time.perf_counter()
    if value<=0:raise RuntimeError('Scoring stage wall budget exceeded')
    return value


def validate_calibration(f,data):
    calibration=read(ROOT/'calibration.json');rows=read(ROOT/'development-scores.json');cases=data['development']['cases']
    if (calibration['freeze']!=digest(f) or calibration['development_scores_sha256']!=sha(ROOT/'development-scores.json')
        or calibration['minilm_profile_sha256']!=sha(PROFILE) or not calibration['acceptance_unopened']
        or set(rows)!={'lexical','minilm'}):raise ValueError('Calibration seal differs')
    for backend,values in rows.items():
        if len(values)!=40 or [x['id'] for x in values]!=[x['id'] for x in cases]:raise ValueError('Development coverage differs')
        for c,r in zip(cases,values,strict=True):
            if set(r['scores'])!={o['id'] for o in c['options']}:raise ValueError('Development score IDs differ')
            replay=decide_from_scores(c['options'],[r['scores'][o['id']] for o in c['options']],DecisionProfile(-2.,'Saved development replay'))
            if any(r[k]!=getattr(replay,k) for k in ['forced_choice_id','top_score','margin','choice_id']):raise ValueError('Development score arithmetic differs')
        if calibration['thresholds'][backend]!=fit_threshold(cases,values):raise ValueError('Threshold not reproduced by fixed rule')
    profile=DecisionProfile.load(PROFILE)
    if profile.threshold!=calibration['thresholds']['minilm'] or profile.scope!=PROFILE_SCOPE:
        raise ValueError('Candidate profile differs from calibrated rule/scope')
    return calibration


def calibrate():
    f,data=check();guard(['calibration-started.json','calibration.json','scores.json','summary.json'])
    if PROFILE.exists():raise FileExistsError('Profile already exists')
    write_new(ROOT/'calibration-started.json',{'freeze':digest(f)})
    start=time.perf_counter();deadline=start+3600;cases=data['development']['cases'];rows={'lexical':[],'minilm':[]}
    router=Router(DecisionProfile(-2.,'Development scoring only'),device='mps',local_files_only=True)
    for c in cases:
        remaining(deadline)
        rows['lexical'].append({'id':c['id'],**decide_from_scores(c['options'],lexical_scores(c),DecisionProfile(-2.,'Lexical development score rule')).to_dict()})
        rows['minilm'].append({'id':c['id'],**router.decide(c['request'],c['options']).to_dict()})
        remaining(deadline)
    thresholds={a:fit_threshold(cases,v) for a,v in rows.items()}
    write_new(ROOT/'development-scores.json',rows)
    profile=DecisionProfile(thresholds['minilm'],PROFILE_SCOPE)
    write_new(PROFILE,{**asdict(profile),'status':'experimental, acceptance not yet opened at creation','calibration_rule':SPEC['calibration'],
                       'development_data_sha256':sha(DATA['development']),'freeze':digest(f),'score_status':'Raw cosine, not calibrated confidence'})
    write_new(ROOT/'calibration.json',{'freeze':digest(f),'development_scores_sha256':sha(ROOT/'development-scores.json'),
        'thresholds':thresholds,'lexical_backend':SPEC['lexical'],'minilm_profile_sha256':sha(PROFILE),
        'development_scoring_seconds':time.perf_counter()-start,'acceptance_unopened':True})


def rss():
    value=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    return int(value if sys.platform=='darwin' else value*1024)


def cold():
    c=read(DATA['development'])['cases'][0];start=time.perf_counter()
    router=Router.from_profile(PROFILE,device='mps',local_files_only=True)
    decision=router.decide(c['request'],c['options']);router.sync()
    print(json.dumps({'load_and_first_decision_seconds':time.perf_counter()-start,'peak_process_rss_bytes':rss(),
                      'choice_id':decision.choice_id,'forced_choice_id':decision.forced_choice_id}))


def evaluate():
    import torch
    f,data=check();guard(['evaluation-started.json','scores.json','summary.json'])
    calibration=validate_calibration(f,data)
    write_new(ROOT/'evaluation-started.json',{'freeze':digest(f),'calibration':digest(calibration)})
    start=time.perf_counter();deadline=start+3600;cases=data['acceptance']['cases'];rows={'lexical':[],'minilm':[]};latencies=[];fixture_errors=[]
    router=Router.from_profile(PROFILE,device='mps',local_files_only=True)
    warm=data['development']['cases'][0];router.decide(warm['request'],warm['options']);router.sync()
    for c in cases:
        remaining(deadline)
        try:
            lexical=decide_from_scores(c['options'],lexical_scores(c),DecisionProfile(calibration['thresholds']['lexical'],'Lexical TF-IDF baseline, not a MiniLM profile'))
            rows['lexical'].append({'id':c['id'],**lexical.to_dict()})
        except Exception as exc:rows['lexical'].append({'id':c['id'],'error':type(exc).__name__+': '+str(exc)})
        try:
            router.prepare(c['options']);router.sync();tick=time.perf_counter()
            decision=router.decide(c['request'],c['options']);router.sync();elapsed=(time.perf_counter()-tick)*1000;latencies.append(elapsed)
            rows['minilm'].append({'id':c['id'],**decision.to_dict(),'cached_latency_ms':elapsed})
            reverse=router.decide(c['request'],list(reversed(c['options'])))
            renamed=[{'id':f'new-{i}','text':o['text']} for i,o in enumerate(c['options'])];mapping={o['id']:r['id'] for o,r in zip(c['options'],renamed,strict=True)}
            changed=router.decide(c['request'],renamed)
            if (reverse.choice_id!=decision.choice_id or reverse.forced_choice_id!=decision.forced_choice_id
                or changed.choice_id!=(None if decision.choice_id is None else mapping[decision.choice_id])
                or changed.forced_choice_id!=mapping[decision.forced_choice_id]):fixture_errors.append(c['id']+': warm order/ID invariance')
        except Exception as exc:
            if not rows['minilm'] or rows['minilm'][-1]['id']!=c['id']:rows['minilm'].append({'id':c['id'],'error':type(exc).__name__+': '+str(exc)})
            else:fixture_errors.append(c['id']+': fixture '+type(exc).__name__)
        remaining(deadline)
    write_new(ROOT/'scores.json',rows)
    changed_times=[]
    for c in [c for c in data['development']['cases'] if c['gold'] is not None]:
        remaining(deadline)
        router.clear_cache();router.sync();tick=time.perf_counter();router.decide(c['request'],c['options']);router.sync();changed_times.append((time.perf_counter()-tick)*1000)
        remaining(deadline)
    # Exercise cold cache with both permutation and ID changes on fixed dev inputs.
    for c in data['development']['cases'][:10]:
        remaining(deadline)
        router.clear_cache();original=router.decide(c['request'],c['options'])
        renamed=[{'id':f'cold-{i}','text':o['text']} for i,o in enumerate(c['options'])];mapping={o['id']:n['id'] for o,n in zip(c['options'],renamed,strict=True)}
        router.clear_cache();fresh=router.decide(c['request'],list(reversed(renamed)))
        if (fresh.choice_id!=(None if original.choice_id is None else mapping[original.choice_id]) or fresh.forced_choice_id!=mapping[original.forced_choice_id]):fixture_errors.append(c['id']+': cold order/ID invariance')
        remaining(deadline)
    remaining(deadline)
    c=warm;router.clear_cache();router.decide(c['request'],c['options'])
    altered=[dict(o) for o in c['options']];altered[0]['text']+=' Support action.'
    changed=router.decide(c['request'],altered);router.clear_cache();fresh=router.decide(c['request'],altered)
    if (changed.choice_id!=fresh.choice_id or changed.forced_choice_id!=fresh.forced_choice_id
        or max(abs(changed.scores[k]-fresh.scores[k]) for k in changed.scores)>1e-5):fixture_errors.append('same ID changed text vs clear cache')
    try:router.decide('word '*129,warm['options']);fixture_errors.append('overlength accepted')
    except ValueError:pass
    remaining(deadline)
    model=router.describe();model['serialized_weight_bytes']=(SNAPSHOT/'model.safetensors').stat().st_size
    peak=rss();mps={'current_tensor_bytes':torch.mps.current_allocated_memory(),'driver_allocated_bytes':torch.mps.driver_allocated_memory(),'note':'Different overlapping accounting views; do not add to process RSS'}
    result={a:metrics(cases,v) for a,v in rows.items()};p95=float(np.quantile(latencies,.95)) if len(latencies)==100 else None
    gates={'forced_choice_quality':result['minilm']['supported_forced_choice_correct']>=72,
           'correct_accepted_coverage':result['minilm']['supported_correct_accepted']>=68,
           'none_acceptance':result['minilm']['none_accepted']<=1,
           'useful_no_worse_than_lexical':result['minilm']['supported_correct_accepted']>=result['lexical']['supported_correct_accepted'],
           'no_errors':all(v['errors']==0 for v in result.values()),'invariance_and_limits':not fixture_errors,
           'cached_p95':p95 is not None and p95<=20.,'weight_bytes':max(model['parameter_bytes'],model['serialized_weight_bytes'])<=100_000_000}
    del router;gc.collect();torch.mps.empty_cache()
    cold_runs=[]
    for _ in range(3):
        budget=remaining(deadline);tick=time.perf_counter();run=subprocess.run([sys.executable,'-m','yus.runtime_acceptance','cold'],capture_output=True,text=True,timeout=min(120,budget),check=True)
        cold_runs.append({'launch_to_exit_seconds':time.perf_counter()-tick,**json.loads(run.stdout.strip().splitlines()[-1])})
        remaining(deadline)
    main_peak=max(peak,rss());measured_peak=max([main_peak]+[r['peak_process_rss_bytes'] for r in cold_runs])
    gates['process_peak_rss']=measured_peak<=1_000_000_000
    write_new(ROOT/'summary.json',{'freeze':digest(f),'calibration':digest(calibration),'scores_sha256':sha(ROOT/'scores.json'),
        'metrics':result,'gates':gates,'acceptance_pass':all(gates.values()),'model':model,'fixture_errors':fixture_errors,
        'cached_latency_ms':{'n':len(latencies),'median':float(np.median(latencies)) if latencies else None,'p95':p95,'max':max(latencies) if latencies else None},
        'uncached_changed_options_ms':{'n':len(changed_times),'median':float(np.median(changed_times)),'p95':float(np.quantile(changed_times,.95))},
        'peak_process_rss_bytes':measured_peak,'main_process_peak_rss_bytes':main_peak,
        'rss_gate_scope':'maximum measured high-water RSS across main and3cold child processes; not summed',
        'mps_memory':mps,'cold_runs':cold_runs,'evaluation_wall_seconds':time.perf_counter()-start,
        'status':'experimental prototype; no production or general reliability claim','human_validated':False,
        'protected_final_untouched':True,'no_training':True,'no_post_acceptance_retuning':True})


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('stage',choices=['freeze','calibrate','evaluate','cold']);args=p.parse_args()
    try:globals()[args.stage]()
    except Exception as exc:
        if args.stage in ['calibrate','evaluate'] and not isinstance(exc,FileExistsError):
            write_new(ROOT/f'{args.stage}-failed.json',{'error':type(exc).__name__,'message':str(exc)})
        raise
