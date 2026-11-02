"""One guarded joint-pair qualification; no training or held-out paths.

Importing this module never imports a model/tokenizer or loads weights. Exact
execution approval, source/data/code/assets and package hashes precede forwards.
"""
from __future__ import annotations
import argparse
import hashlib
import importlib.metadata
import json
import math
import os
from pathlib import Path
import resource
import subprocess
import sys
import time

ROOT = Path(__file__).resolve().parents[2]
STUDY = ROOT / 'research/joint-pair-v1'
MODEL = 'cross-encoder/ms-marco-TinyBERT-L2-v2'
REVISION = '81d1926f67cb8eee2c2be17ca9f793c7c3bd20cc'
APPROVAL_STATUS = 'approved_exact_joint_pair_v1_execution'


def sha(path): return hashlib.sha256(Path(path).read_bytes()).hexdigest()
def read(path): return json.loads(Path(path).read_text())
def write(path, value):
    with Path(path).open('x') as f:
        json.dump(value, f, indent=2, allow_nan=False); f.write('\n')


def checked_plan():
    plan = read(STUDY/'execution-plan.json')
    approval = read(STUDY/'execution-review.json')
    if approval.get('status') != APPROVAL_STATUS or approval.get('plan_sha256') != sha(STUDY/'execution-plan.json'):
        raise ValueError('Exact independent execution clearance required')
    for group in ('files_sha256', 'code_sha256', 'model_assets_sha256'):
        bindings = plan[group]
        if not bindings: raise ValueError('Empty execution binding: '+group)
        for path, expected in bindings.items():
            if sha(ROOT/path) != expected: raise ValueError('Reviewed input changed: '+path)
    if plan['code_sha256'].get('src/yus/joint_pair_pilot.py') != sha(__file__):
        raise ValueError('This executable not bound')
    if approval.get('code_sha256') != plan['code_sha256']:
        raise ValueError('Code approval differs')
    if plan.get('candidate') != {'model': MODEL, 'revision': REVISION}:
        raise ValueError('Unapproved candidate')
    if plan.get('repetitions') != 30 or plan.get('cold_trials') != 3 or plan.get('menu_sizes') != [2,4,8]:
        raise ValueError('Unapproved cost schedule')
    for name, version in plan['packages'].items():
        if importlib.metadata.version(name) != version: raise ValueError('Package changed: '+name)
    return plan


def text(value):
    if not isinstance(value, str) or not value.strip() or len(value)>2048:
        raise ValueError('Nonempty text <=2048 characters required')


def validate_cases(cases):
    if len(cases) != 32 or len({c['id'] for c in cases}) != 32:
        raise ValueError('Exactly32 unique cases required')
    for c in cases:
        text(c['request']); opts=c['options']; ids=[o['id'] for o in opts]
        if len(opts)!=2 or len(set(ids))!=2 or len({o['text'] for o in opts})!=2:
            raise ValueError('Complete unique two-option menu required')
        for o in opts: text(o['text'])
        if not set(c['valid_option_ids'])<=set(ids) or len(set(c['valid_option_ids']))!=len(c['valid_option_ids']):
            raise ValueError('Invalid complete valid set')
        if not c.get('family') or not c.get('category'): raise ValueError('Strata required')
        if c.get('label_state', 'supported' if c['valid_option_ids'] else 'known_none') != ('supported' if c['valid_option_ids'] else 'known_none'):
            raise ValueError('Unknown case cannot be silently scored as none')
    if sum(bool(c['valid_option_ids']) for c in cases)!=16:
        raise ValueError('Exactly16 supported and16 known-none required')


def decide(scores, threshold):
    if not scores or not all(isinstance(x,(int,float)) and math.isfinite(x) for x in scores.values()):
        raise ValueError('Finite nonempty scores required')
    top=max(scores.values()); winners=[k for k,v in scores.items() if v==top]
    choice=winners[0] if len(winners)==1 and top>=threshold else None
    return {'choice':choice, 'top':winners[0] if len(winners)==1 else None,
            'score':top, 'tie':len(winners)>1, 'scores':scores}


def calibrate(cases, rows):
    validate_cases(cases)
    if [r['id'] for r in rows]!=[c['id'] for c in cases]: raise ValueError('Rows do not match calibration')
    values=[]
    for c,r in zip(cases,rows,strict=True):
        if set(r['scores'])!={o['id'] for o in c['options']}:raise ValueError('Score menu mismatch')
        decide(r['scores'],0)
        if not c['valid_option_ids']: values.append(max(r['scores'].values()))
    return math.nextafter(max(values),math.inf)


def metrics(cases, rows, threshold):
    if [r['id'] for r in rows]!=[c['id'] for c in cases]:raise ValueError('Rows/order mismatch')
    def count(pairs):
        out={k:0 for k in ('total','supported','known_none','forced_correct','correct_accepted','wrong_supported_accepted','supported_refused','known_none_refused','known_none_accepted','ties','errors')}
        for c,r in pairs:
            if set(r['scores'])!={o['id'] for o in c['options']}:raise ValueError('Score menu mismatch')
            d=decide(r['scores'],threshold); valid=set(c['valid_option_ids']);out['total']+=1;out['ties']+=d['tie']
            if valid:
                out['supported']+=1;out['forced_correct']+=d['top'] in valid
                out['correct_accepted']+=d['choice'] in valid
                out['wrong_supported_accepted']+=d['choice'] is not None and d['choice'] not in valid
                out['supported_refused']+=d['choice'] is None
            else:
                out['known_none']+=1;out['known_none_refused']+=d['choice'] is None
                out['known_none_accepted']+=d['choice'] is not None
        return out
    pairs=list(zip(cases,rows,strict=True))
    return {'counts':count(pairs), **{key:{v:count([(c,r) for c,r in pairs if c[key]==v]) for v in sorted({c[key] for c in cases})} for key in ('category','family')}}


def quality_gates(m):
    c=m['counts']
    return {'counts':c['supported']==16 and c['known_none']==16,
            'forced15of16':c['forced_correct']>=15,'useful14of16':c['correct_accepted']>=14,
            'wrong_supported0':c['wrong_supported_accepted']==0,'none_accepted0':c['known_none_accepted']==0,
            'errors0':c['errors']==0,'ties0':c['ties']==0}


def quantiles(xs):
    xs=sorted(xs)
    if not xs: raise ValueError('Missing timing trials')
    return {'n':len(xs),'p50':xs[math.ceil(.5*len(xs))-1],'p95':xs[math.ceil(.95*len(xs))-1],'max':max(xs)}


class JointScorer:
    """Standalone pair scorer. No output cache or vector cache."""
    def __init__(self, path, device='mps'):
        import torch
        from transformers import AutoTokenizer, AutoModelForSequenceClassification
        self.torch=torch;self.device=device
        self.tokenizer=AutoTokenizer.from_pretrained(path,local_files_only=True,trust_remote_code=False)
        self.model=AutoModelForSequenceClassification.from_pretrained(path,local_files_only=True,trust_remote_code=False).float().eval().to(device)
        if self.model.config.num_labels!=1 or self.model.config.num_hidden_layers!=2 or self.model.config.hidden_size!=128:
            raise ValueError('Unexpected candidate architecture')
        if sum(p.numel() for p in self.model.parameters())!=4386049 or sum(p.numel()*p.element_size() for p in self.model.parameters())!=17544196:
            raise ValueError('Candidate parameter payload changed')
    def sync(self):
        if self.device=='mps':self.torch.mps.synchronize()
        elif self.device.startswith('cuda'):self.torch.cuda.synchronize()
    def clear(self): pass
    def score(self,request,options):
        text(request)
        if len(self.tokenizer(request,add_special_tokens=True,truncation=False)['input_ids'])>128:raise ValueError('Request overflow')
        if not 2<=len(options)<=8 or len({o['id'] for o in options})!=len(options):raise ValueError('Invalid menu')
        for o in options:
            text(o['text'])
            if len(self.tokenizer(o['text'],add_special_tokens=True,truncation=False)['input_ids'])>256:raise ValueError('Tool overflow')
        pairs=self.tokenizer([request]*len(options),[o['text'] for o in options],padding=True,truncation=False,return_tensors='pt')
        if pairs['input_ids'].shape[1]>512:raise ValueError('Pair overflow; no truncation')
        with self.torch.inference_mode():
            scores=self.model(**{k:v.to(self.device) for k,v in pairs.items()}).logits[:,0].detach().cpu().tolist()
        if len(scores)!=len(options) or not all(math.isfinite(s) for s in scores):raise ValueError('Bad logits')
        return {o['id']:float(s) for o,s in zip(options,scores,strict=True)}
    def describe(self):
        return {'model':MODEL,'revision':REVISION,'parameters':sum(p.numel() for p in self.model.parameters()),
                'parameter_bytes':sum(p.numel()*p.element_size() for p in self.model.parameters()),
                'score':'raw single relevance logit, not probability','cache':'none; repeated requests recompute all pairs'}


class CosineScorer:
    def __init__(self, protocol_sha, device='mps'):
        from .fresh256_runtime import FreshRouter
        self.router=FreshRouter(protocol_sha,device=device,capacity=8)
        d=self.router.describe()
        if (d['parameters'],d['parameter_bytes'])!=(22713216,90852864):raise ValueError('Baseline parameter payload changed')
    def score(self,request,options):return self.router.score(request,options)
    def clear(self):self.router.clear_cache()
    def sync(self):self.router.sync()
    def describe(self):return self.router.describe()


def handler(scorer, fixture, threshold):
    """Include score validation, policy and JSON serialization in timed handler."""
    return json.dumps(decide(scorer.score(fixture['request'],fixture['options']),threshold),allow_nan=False,separators=(',',':'))


def build_fixtures(cases, pool):
    # First eight native pool tools must equal complete CAL menu unions.
    # Remaining eight are source descriptions only, no development requests.
    options=pool['options']
    if len(options)!=16 or len({o['text'] for o in options})!=16 or len({o['id'] for o in options})!=16:
        raise ValueError('Exactly16 distinct native source tools required for real capacity8 eviction')
    for o in options:text(o['text'])
    cal_texts={o['text'] for c in cases for o in c['options']}
    if len(cal_texts)!=8 or {o['text'] for o in options[:8]}!=cal_texts:
        raise ValueError('First eight pool tools must be exactly all CAL tools')
    request=sorted(cases,key=lambda c:c['id'])[0]['request']
    fixtures={}
    for n in (2,4,8):
        fixtures[str(n)]={'request':request,'options':options[:n]}
    return fixtures,options


def check_job(job, plan):
    if job['model'] not in ('joint','cosine') or job['device']!='mps':raise ValueError('Unapproved model/device')
    cal=read(STUDY/'calibration.json')['cases'];validate_cases(cal)
    if job['mode']=='quality':
        if job['split'] not in ('calibration','development'):raise ValueError('Unapproved split')
        cases=read(STUDY/(job['split']+'.json'))['cases'];validate_cases(cases)
        if job.get('cases_sha256')!=sha(STUDY/(job['split']+'.json')):raise ValueError('Case binding differs')
        if job['split']=='development' and not job.get('calibration_path'):raise ValueError('Fresh calibration required')
        if job['split']=='calibration' and job.get('calibration_path'):raise ValueError('Calibration must be unprofiled')
        return cases
    if job['mode'] not in ('cold','cost') or job['menu_size'] not in (2,4,8):raise ValueError('Unapproved job')
    if not job.get('calibration_path'):raise ValueError('Cost requires frozen calibration')
    if job['mode']=='cost' and job.get('repetitions')!=30:raise ValueError('Unapproved repetitions')
    fixtures,options=build_fixtures(cal,read(STUDY/'cost-pool.json'))
    return fixtures[str(job['menu_size'])],options


def threshold_for_job(job,plan):
    if not job.get('calibration_path'):return 0.0
    p=Path(job['calibration_path']).resolve()
    if p.parent!=Path(job['run_dir']).resolve() or p.name!=job['model']+'-calibration.json':raise ValueError('Invalid calibration path')
    result=read(p)
    if result.get('model')!=job['model'] or result.get('plan_sha256')!=sha(STUDY/'execution-plan.json'):raise ValueError('Calibration model/plan differs')
    if result.get('cases_sha256')!=sha(STUDY/'calibration.json'):raise ValueError('Calibration data differs')
    return calibrate(read(STUDY/'calibration.json')['cases'],result['rows'])


def token_preflight(output):
    """Exact separately reviewed tokenizer-only qualification, no model classes."""
    output=Path(output)
    if output.exists() or output.with_suffix('.started.json').exists():
        raise ValueError('Tokenizer audit already attempted; no silent retry')
    plan=read(STUDY/'execution-plan.json');review=read(STUDY/'token-review.json')
    if review.get('status')!='approved_exact_joint_pair_tokenizers_only' or review.get('plan_sha256')!=sha(STUDY/'execution-plan.json'):
        raise ValueError('Exact tokenizer-only review required')
    for group in ('files_sha256','code_sha256','model_assets_sha256'):
        for path,h in plan[group].items():
            if sha(ROOT/path)!=h:raise ValueError('Frozen file changed: '+path)
    if plan['code_sha256'].get('src/yus/joint_pair_pilot.py')!=sha(__file__):raise ValueError('Tokenizer executable unbound')
    for package,v in plan['packages'].items():
        if importlib.metadata.version(package)!=v:raise ValueError('Package changed')
    write(output.with_suffix('.started.json'),{'plan_sha256':sha(STUDY/'execution-plan.json'),'scope':'tokenizers only'})
    from transformers import AutoTokenizer
    result={'status':'qualified_tokenizers_only_no_model_load','models':{}}
    for model,path in [('joint',plan['candidate_path']),('cosine',plan['baseline_path'])]:
        tokenizer=AutoTokenizer.from_pretrained(path,local_files_only=True,trust_remote_code=False)
        rows=[]
        for split in ('calibration','development'):
            cases=read(STUDY/(split+'.json'))['cases'];validate_cases(cases)
            for c in cases:
                q=len(tokenizer(c['request'],truncation=False)['input_ids'])
                tools=[len(tokenizer(o['text'],truncation=False)['input_ids']) for o in c['options']]
                pairs=[len(tokenizer(c['request'],o['text'],truncation=False)['input_ids']) for o in c['options']]
                if q>128 or max(tools)>256 or max(pairs)>512:raise ValueError('Whole input overflow')
                rows.append({'split':split,'id':c['id'],'request_tokens':q,'tool_tokens':tools,'pair_tokens':pairs})
        result['models'][model]=rows
    result['plan_sha256']=sha(STUDY/'execution-plan.json');write(output,result)


def worker(job_path, output):
    plan=checked_plan();job=read(job_path)
    # Child job must live inside the approved exclusive run directory.
    run_dir=Path(job['run_dir']).resolve()
    if run_dir.parent!=(ROOT/'benchmarks/runs/joint-pair-v1').resolve():raise ValueError('Output scope differs')
    if Path(job_path).resolve().parent!=run_dir or Path(output).resolve().parent!=run_dir:raise ValueError('Job path differs')
    if job.get('plan_sha256')!=sha(STUDY/'execution-plan.json'):raise ValueError('Job plan differs')
    payload=check_job(job,plan);threshold=threshold_for_job(job,plan)
    if job['mode']=='quality':expected=job['model']+'-'+job['split']
    elif job['mode']=='cost':expected=job['model']+'-cost-'+str(job['menu_size'])
    else:
        if type(job.get('trial_index')) is not int or job['trial_index'] not in range(3):raise ValueError('Unapproved cold index')
        expected=f"{job['model']}-cold-{job['menu_size']}-{job['trial_index']}"
    if Path(job_path).name!=expected+'.job.json' or Path(output).name!=expected+'.json':raise ValueError('Unapproved worker job name')
    if Path(output).exists():raise ValueError('Worker output already exists; no retry')
    write(run_dir/(Path(job_path).stem+'.started.json'),{'job_sha256':sha(job_path),'started_ns':time.perf_counter_ns()})
    import torch
    torch.set_num_threads(1);torch.set_num_interop_threads(1)
    started=time.perf_counter_ns()
    scorer=JointScorer(plan['candidate_path']) if job['model']=='joint' else CosineScorer(plan['protocol_sha256'])
    scorer.sync();load_ms=(time.perf_counter_ns()-started)/1e6
    result={'model':job['model'],'mode':job['mode'],'plan_sha256':job['plan_sha256'],'load_ms':load_ms,'threshold':threshold,'description':scorer.describe()}
    def timed(fixture):
        scorer.sync();t=time.perf_counter_ns();encoded=handler(scorer,fixture,threshold);scorer.sync();end=time.perf_counter_ns()
        return (end-t)/1e6,end,encoded
    if job['mode']=='quality':
        result['cases_sha256']=job['cases_sha256'];result['rows']=[]
        for c in payload:result['rows'].append({'id':c['id'],'scores':scorer.score(c['request'],c['options'])})
        scorer.sync();result['quality']=None
        if job['split']=='development':result['quality']=metrics(payload,result['rows'],threshold)
    else:
        fixture,options=payload
        first,end,_=timed(fixture)
        result.update({'menu_size':job['menu_size'],'first_whole_handler_ms':first,'launch_to_first_response_ms':(end-job['launch_ns'])/1e6,'launch_timing_note':'Includes exact research guard hashes and imports before load; not pure production startup'})
        if job['mode']=='cost':
            values={k:[] for k in ('warm_empty_menu','repeated','one_changed','all_changed','pressure_revisit')}
            n=job['menu_size']
            # All changed tools use unchanged native source descriptions. No padding.
            one={'request':fixture['request'],'options':fixture['options'][:-1]+[options[n] if n<len(options) else options[0]]}
            alt=options[n:n+n] if len(options)>=2*n else list(reversed(options[:n]))
            changed={'request':fixture['request'],'options':alt}
            result['cost_scope']={'native_option_texts':len(options),'vector_cache_capacity':8 if job['model']=='cosine' else None,
                'eviction_exercised':job['model']=='cosine','note':'Prospective research capacity8, not legacy256.16native source texts include development descriptions only, not development requests/labels.'}
            for _ in range(30):
                scorer.clear();values['warm_empty_menu'].append(timed(fixture)[0])
                values['repeated'].append(timed(fixture)[0])
                scorer.clear();timed(fixture);values['one_changed'].append(timed(one)[0])
                scorer.clear();timed(fixture);values['all_changed'].append(timed(changed)[0])
                scorer.clear()
                for offset in range(0,len(options),n):
                    chunk=options[offset:offset+n]
                    if len(chunk)>=2:timed({'request':fixture['request'],'options':chunk})
                values['pressure_revisit'].append(timed(fixture)[0])
            result['timings_ms']=values;result['summary_ms']={k:quantiles(v) for k,v in values.items()}
    result['peak_process_rss_bytes']=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss*(1 if sys.platform=='darwin' else 1024)
    checked_plan();write(output,result)


def run(output):
    plan=checked_plan();output=Path(output).resolve()
    if output.parent!=(ROOT/'benchmarks/runs/joint-pair-v1').resolve():raise ValueError('Output scope differs')
    output.mkdir(parents=True,exist_ok=False);started=time.perf_counter();stages=[]
    write(output/'freeze.json',{'plan_sha256':sha(STUDY/'execution-plan.json'),'plan':plan})
    def child(name,job):
        checked_plan();remaining=3600-(time.perf_counter()-started)
        if remaining<=0:raise TimeoutError('Hard3600second wall budget')
        job={**job,'run_dir':str(output),'plan_sha256':sha(STUDY/'execution-plan.json'),'device':'mps','launch_ns':time.perf_counter_ns()}
        jp=output/(name+'.job.json');op=output/(name+'.json');write(jp,job)
        p=subprocess.run([sys.executable,'-m','yus.joint_pair_pilot','--worker',str(jp),'--output',str(op)],cwd=ROOT,
            env={**os.environ,'HF_HUB_OFFLINE':'1','TRANSFORMERS_OFFLINE':'1','PYTHONHASHSEED':'87','OMP_NUM_THREADS':'1','MKL_NUM_THREADS':'1'},
            capture_output=True,text=True,timeout=min(180,remaining))
        (output/(name+'.log')).write_text(p.stdout+'\n'+p.stderr)
        if p.returncode or not op.exists():raise RuntimeError(name+' failed; see saved log')
        stages.append(name);checked_plan();return read(op)
    try:
        results={}
        for model in ('cosine','joint'):
            cal=child(model+'-calibration',{'mode':'quality','split':'calibration','model':model,'cases_sha256':sha(STUDY/'calibration.json')})
            threshold=calibrate(read(STUDY/'calibration.json')['cases'],cal['rows'])
            write(output/(model+'-profile.json'),{'threshold':threshold,'model':model,'calibration_sha256':sha(output/(model+'-calibration.json'))})
            binding={'model':model,'calibration_path':str(output/(model+'-calibration.json'))}
            dev=child(model+'-development',{**binding,'mode':'quality','split':'development','cases_sha256':sha(STUDY/'development.json')})
            results[model]={'threshold':threshold,'calibration_quality':metrics(read(STUDY/'calibration.json')['cases'],cal['rows'],threshold),'quality':dev['quality'],'quality_gates':quality_gates(dev['quality']),'quality_peak_rss_bytes':max(cal['peak_process_rss_bytes'],dev['peak_process_rss_bytes'])}
        for model in ('cosine','joint'):
            binding={'model':model,'calibration_path':str(output/(model+'-calibration.json'))}
            costs={}
            for n in (2,4,8):
                cold=[child(f'{model}-cold-{n}-{i}',{**binding,'mode':'cold','menu_size':n,'trial_index':i}) for i in range(3)]
                warm=child(f'{model}-cost-{n}',{**binding,'mode':'cost','menu_size':n,'repetitions':30})
                costs[str(n)]={'cold':cold,'warm':warm,'fresh_first_ms':quantiles([r['first_whole_handler_ms'] for r in cold]),'launch_first_ms':quantiles([r['launch_to_first_response_ms'] for r in cold])}
            results[model]['cost']=costs
        relative={k:results['joint']['quality']['counts'][k]>=results['cosine']['quality']['counts'][k] for k in ('forced_correct','correct_accepted')}
        relative.update({k:results['joint']['quality']['counts'][k]<=results['cosine']['quality']['counts'][k] for k in ('wrong_supported_accepted','known_none_accepted')})
        for model in ('cosine','joint'):
            r=results[model];asset_paths=plan['deployed_asset_paths'][model]
            r['artifact_bytes']=sum(Path(p).stat().st_size for p in asset_paths)
            r['checkpoint_bytes']=Path(plan['checkpoint_paths'][model]).stat().st_size
            r['profile_bytes']=(output/(model+'-profile.json')).stat().st_size
            r['cost_gates']={'weights100MB':r['checkpoint_bytes']+r['profile_bytes']<=100000000,
                'rss1GB':max([r['quality_peak_rss_bytes']]+[x['peak_process_rss_bytes'] for c in r['cost'].values() for x in [*c['cold'],c['warm']]])<=1000000000,
                'repeated20ms':all(c['warm']['summary_ms']['repeated']['p95']<=20 for c in r['cost'].values()),
                'fresh_first100ms':all(c['fresh_first_ms']['p95']<=100 for c in r['cost'].values()),
                'warm_uncached100ms':all(c['warm']['summary_ms']['warm_empty_menu']['p95']<=100 for c in r['cost'].values()),
                **{k+'100ms':all(c['warm']['summary_ms'][k]['p95']<=100 for c in r['cost'].values()) for k in ('one_changed','all_changed','pressure_revisit')}}
        if time.perf_counter()-started>3600:raise TimeoutError('Hard3600second wall budget exceeded before final report')
        checked_plan()
        passed=all(results['joint']['quality_gates'].values()) and all(relative.values()) and all(results['joint']['cost_gates'].values())
        report={'status':'qualified_candidate_diagnostic_only' if passed else 'candidate_rejected', 'relative_quality_gates':relative,'results':results,'stages':stages,'elapsed_seconds':time.perf_counter()-started,
                'limits':['No held-out access','No training or threshold search','Baseline research cache capacity8 differs from legacy256; not a legacy256 eviction result']}
        write(output/'report.json',report);return report
    except BaseException as e:
        write(output/'failure.json',{'status':'failed_no_retry','error':repr(e),'stages':stages,'elapsed_seconds':time.perf_counter()-started});raise


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--worker');p.add_argument('--tokens',action='store_true');p.add_argument('--output',required=True);a=p.parse_args()
    if a.tokens:token_preflight(a.output)
    elif a.worker:worker(a.worker,a.output)
    else:run(a.output)
