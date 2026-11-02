"""Guarded one-recipe satisfaction pilot. No models imported at module import."""
from pathlib import Path
from collections import Counter
import argparse
import hashlib
import importlib.metadata
import json
import math
import os
import random
import resource
import subprocess
import sys
import time
from .joint_pair_pilot import read, sha, write, metrics, quantiles, decide, handler, text

ROOT=Path(__file__).resolve().parents[2]
STUDY=ROOT/'research/satisfaction-training-v1'
DATA=ROOT/'research/satisfaction-data-v1/exports'
RUNS=ROOT/'benchmarks/runs/satisfaction-training-v1'


def check(token_only=False):
    p=read(STUDY/'plan.json');a=read(STUDY/('token-review.json' if token_only else 'execution-review.json'))
    status='approved_satisfaction_tokenizers_only' if token_only else 'approved_exact_satisfaction_training_once'
    if a.get('status')!=status or a.get('plan_sha256')!=sha(STUDY/'plan.json'):raise ValueError('Exact independent approval required')
    for group in ('files_sha256','code_sha256','model_assets_sha256'):
        if not p[group]:raise ValueError('Empty binding')
        for name,h in p[group].items():
            if sha(ROOT/name)!=h:raise ValueError('Changed frozen file: '+name)
    if p['code_sha256'].get('src/yus/satisfaction_training.py')!=sha(__file__):raise ValueError('Executable unbound')
    for package,version in p['packages'].items():
        if importlib.metadata.version(package)!=version:raise ValueError('Package changed')
    if p['jobs']!=31 or p['steps']!=128 or p['seed']!=87:raise ValueError('Schedule differs')
    if not token_only and a.get('token_audit_sha256')!=sha(STUDY/'token-audit.json'):raise ValueError('Token audit unbound')
    return p


def split_cases(split):
    if split not in ('train','calibration','development'):raise ValueError('Unapproved partition')
    rows=[json.loads(line)for line in (DATA/(split+'.jsonl')).read_text().splitlines()if line.strip()]
    expected=64 if split=='train' else 16
    if len(rows)!=expected or len({r['id']for r in rows})!=expected:raise ValueError('Wrong split counts')
    cases=[]
    for r in rows:
        if set(r['input'])!={'request','options'} or any(set(o)!={'id','text'}for o in r['input']['options']):raise ValueError('Input contains oracle fields')
        opts=r['input']['options'];valid=r['target']['valid_option_ids'];state=r['target']['label_state']
        text(r['input']['request'])
        if len(opts)!=2 or len({o['id']for o in opts})!=2 or len({o['text']for o in opts})!=2:raise ValueError('Complete menu required')
        for o in opts:text(o['text'])
        if len(valid)!=len(set(valid)) or not set(valid)<={o['id']for o in opts}:raise ValueError('Invalid valid set')
        if state!=('supported' if valid else 'known_none') or r['metadata']['split']!=split:raise ValueError('Unknown or wrong partition')
        cases.append({'id':r['id'],**r['input'],**r['target'],'family':r['metadata']['family'],'category':r['metadata']['category'],'component':r['metadata']['component']})
    if sum(bool(c['valid_option_ids'])for c in cases)!=expected//2:raise ValueError('Unbalanced split')
    return cases


def batches(cases):
    """Each fitting request appears once per epoch; no score-dependent sampling."""
    if len(cases)!=64:raise ValueError('Exactly64 fitting requests')
    pos=[c for c in cases if c['valid_option_ids']];neg=[c for c in cases if not c['valid_option_ids']]
    if len(pos)!=32 or len(neg)!=32:raise ValueError('Balanced32/32 required')
    rng=random.Random(87)
    for epoch in range(16):
        pp=pos.copy();nn=neg.copy();rng.shuffle(pp);rng.shuffle(nn)
        for offset in range(0,32,4):
            batch=pp[offset:offset+4]+nn[offset:offset+4]
            yield epoch,batch


def balanced_hinge(scores,labels):
    import torch
    positive=labels.bool();negative=~positive
    if not positive.any() or not negative.any():raise ValueError('Both classes required')
    return .5*(1-scores[positive]).mean()+.5*torch.relu(scores[negative]-.2).mean()


def cutoff(cases,rows):
    if len(cases)!=16 or sum(bool(c['valid_option_ids'])for c in cases)!=8:raise ValueError('CAL16/8/8 required')
    if [c['id']for c in cases]!=[r['id']for r in rows]:raise ValueError('CAL rows differ')
    values=[]
    for c,r in zip(cases,rows,strict=True):
        if set(r['scores'])!={o['id']for o in c['options']}:raise ValueError('CAL menu differs')
        decide(r['scores'],0)
        if not c['valid_option_ids']:values.append(max(r['scores'].values()))
    return math.nextafter(max(values),math.inf)


def quality_gates(q):
    c=q['counts']
    return {'counts8and8':c['supported']==8 and c['known_none']==8,'forced7of8':c['forced_correct']>=7,'useful7of8':c['correct_accepted']>=7,
            'wrong_supported0':c['wrong_supported_accepted']==0,'none_accepted0':c['known_none_accepted']==0,'ties0':c['ties']==0,'errors0':c['errors']==0}


def fitted_pair_loss(cases,rows):
    if [c['id']for c in cases]!=[r['id']for r in rows]:raise ValueError('Fit rows differ')
    positive=[];negative=[]
    for c,r in zip(cases,rows,strict=True):
        if set(r['scores'])!={o['id']for o in c['options']}:raise ValueError('Fit menu differs')
        decide(r['scores'],0)
        for key,value in r['scores'].items():
            (positive if key in c['valid_option_ids']else negative).append(value)
    return .5*sum(1-v for v in positive)/len(positive)+.5*sum(max(0,v-.2)for v in negative)/len(negative)


class Scorer:
    def __init__(self,path,p):
        import torch
        from sentence_transformers import SentenceTransformer
        from .fresh256_runtime import FreshRouter
        self.torch=torch
        self.model=SentenceTransformer(str(path),device='mps',local_files_only=True,trust_remote_code=False).float().eval()
        if self.model.max_seq_length!=256 or sum(t.numel()for t in self.model.parameters())!=22713216 or sum(t.numel()*t.element_size()for t in self.model.parameters())!=90852864:raise ValueError('Encoder shape/native budget changed')
        self.router=FreshRouter(p['protocol_sha256'],capacity=8,_backend=self)
    def validate_tokens(self,value,limit):
        text(value)
        if len(self.model.tokenizer(value,truncation=False)['input_ids'])>limit:raise ValueError('Input overflow')
    def encode(self,texts):return self.model.encode(texts,batch_size=8,normalize_embeddings=True,show_progress_bar=False,convert_to_numpy=True)
    def score(self,request,options):return self.router.score(request,options)
    def clear(self):self.router.clear_cache()
    def sync(self):self.torch.mps.synchronize()
    def describe(self):return {'parameters':22713216,'parameter_bytes':90852864,'native_max_tokens':256,'cache_capacity':8,'raw_text':True,'extra_head':False}


def candidate_path(run):
    manifest=read(run/'training.json')
    if manifest['plan_sha256']!=sha(STUDY/'plan.json'):raise ValueError('Training binding differs')
    for f,h in manifest['encoder_files_sha256'].items():
        if sha(run/'encoder'/f)!=h:raise ValueError('Trained checkpoint changed')
    return run/'encoder'


def token_audit(output):
    p=check(True);output=Path(output)
    if output.exists():raise ValueError('Audit already exists')
    write(output.with_suffix('.started.json'),{'plan_sha256':sha(STUDY/'plan.json')})
    from transformers import AutoTokenizer
    tok=AutoTokenizer.from_pretrained(p['initial_path'],local_files_only=True,trust_remote_code=False);rows=[]
    for split in ('train','calibration','development'):
        for c in split_cases(split):
            q=len(tok(c['request'],truncation=False)['input_ids']);tools=[len(tok(o['text'],truncation=False)['input_ids'])for o in c['options']]
            if q>128 or max(tools)>256:raise ValueError('Whole input overflow')
            rows.append({'split':split,'id':c['id'],'request_tokens':q,'tool_tokens':tools})
    # Timing fixtures use only these same complete CAL/TRAIN texts.
    check(True);write(output,{'status':'qualified_tokenizer_only_no_model','plan_sha256':sha(STUDY/'plan.json'),'rows':rows})


def tensor_digest(model):
    h=hashlib.sha256()
    for name,value in model.state_dict().items():h.update(name.encode());h.update(value.detach().cpu().contiguous().numpy().tobytes())
    return h.hexdigest()


def train(p,run):
    # No CAL/DEV deserialization here. Guards hash their bytes, never fit on them.
    fit=split_cases('train');schedule=list(batches(fit));assert len(schedule)==128
    import torch
    import numpy as np
    from sentence_transformers import SentenceTransformer
    random.seed(87);np.random.seed(87);torch.manual_seed(87)
    scorer=Scorer(p['initial_path'],p);model=scorer.model
    if not all(parameter.requires_grad for parameter in model.parameters()):raise ValueError('All encoder parameters must be eligible for training')
    if resource.getrusage(resource.RUSAGE_SELF).ru_maxrss>4000000000:raise MemoryError('Training load RSS4GB budget')
    initial_digest=tensor_digest(model);name,parameter=next(iter(model.named_parameters()));initial_sample=parameter.detach().cpu().clone()
    optimizer=torch.optim.AdamW(model.parameters(),lr=2e-5,weight_decay=.01)
    model.train();losses=[];grads=[];exposures=Counter();start=time.perf_counter()
    for step,(epoch,batch)in enumerate(schedule,1):
        query=[c['request']for c in batch];tools=[o['text']for c in batch for o in c['options']]
        labels=torch.tensor([o['id']in c['valid_option_ids']for c in batch for o in c['options']],device='mps')
        # Exactly24raw sequences: no IDs, targets, evidence or deduplication.
        features=model.tokenize(query+tools);features={k:v.to('mps')if isinstance(v,torch.Tensor)else v for k,v in features.items()}
        optimizer.zero_grad(set_to_none=True)
        z=torch.nn.functional.normalize(model(features)['sentence_embedding'],dim=1)
        cos=(z[:8].repeat_interleave(2,dim=0)*z[8:]).sum(dim=1);loss=balanced_hinge(cos,labels)
        if not torch.isfinite(loss):raise ValueError('Nonfinite loss')
        loss.backward();norm=torch.nn.utils.clip_grad_norm_(model.parameters(),1.,error_if_nonfinite=True);optimizer.step()
        losses.append(float(loss.detach().cpu()));grads.append(float(norm.detach().cpu()));exposures.update(c['id']for c in batch)
        if resource.getrusage(resource.RUSAGE_SELF).ru_maxrss>4000000000:raise MemoryError('Training RSS4GB budget')
        if time.perf_counter()-start>600:raise TimeoutError('Training600second budget')
        if step%16==0:print(json.dumps({'step':step,'loss':losses[-1]}),flush=True)
    scorer.sync();seconds=time.perf_counter()-start;model.eval();scorer.clear()
    final_digest=tensor_digest(model);delta=float((dict(model.named_parameters())[name].detach().cpu()-initial_sample).abs().max())
    if final_digest==initial_digest or not math.isfinite(delta) or delta<=0 or set(exposures.values())!={16}:raise ValueError('No genuine expected learning/exposure')
    probe=sorted(fit,key=lambda c:c['id'])[0];before=scorer.score(probe['request'],probe['options']);scorer.sync()
    model.save_pretrained(str(run/'encoder'),safe_serialization=True)
    assets={str(f.relative_to(run/'encoder')):sha(f)for f in sorted((run/'encoder').rglob('*'))if f.is_file()}
    # Fresh reloading is a TRAIN-only correctness check, not a model choice.
    del optimizer
    reloaded=Scorer(run/'encoder',p);after=reloaded.score(probe['request'],probe['options']);reloaded.sync()
    difference=max(abs(before[k]-after[k])for k in before)
    if difference>1e-5 or tensor_digest(reloaded.model)!=final_digest:raise ValueError('Saved model reload differs')
    rss=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    if rss>4000000000:raise MemoryError('Training/reload RSS4GB budget')
    result={'plan_sha256':sha(STUDY/'plan.json'),'steps':128,'epochs':16,'seed':87,'training_seconds':seconds,'losses':losses,'gradient_norms':grads,
            'request_exposures':dict(exposures),'initial_tensor_sha256':initial_digest,'final_tensor_sha256':final_digest,'sample_parameter':name,'sample_max_abs_change':delta,
            'reload_probe_id':probe['id'],'reload_max_abs_score_difference':difference,'encoder_files_sha256':assets,'parameters':22713216,'peak_process_rss_bytes':rss,
            'input_sequences_per_step':24,'pair_exposures':2048,'positive_pair_exposures':544,'negative_pair_exposures':1504,'no_cal_dev_fitting':True}
    check();write(run/'training.json',result);return result


def fixtures():
    pool=read(STUDY/'cost-pool.json')['options']
    cal=split_cases('calibration');fit=split_cases('train')
    expected=[]
    for cases in (cal,fit):
        for c in cases:
            for o in c['options']:
                if o['id']not in {v['id']for v in expected}:expected.append(o)
    if pool!=expected or len(pool)!=20 or len({o['text']for o in pool})!=20:raise ValueError('Native source pool differs')
    request=sorted(cal,key=lambda c:c['id'])[0]['request']
    return {str(n):{'request':request,'options':pool[:n]}for n in (2,4,8)},pool


def worker(jobpath,output):
    p=check();jobpath=Path(jobpath);output=Path(output);j=read(jobpath);run=Path(j['run_dir']).resolve()
    if run.parent!=RUNS.resolve()or jobpath.resolve().parent!=run or output.resolve().parent!=run or output.exists():raise ValueError('Scope or retry')
    if j['plan_sha256']!=sha(STUDY/'plan.json'):raise ValueError('Plan differs')
    if j['mode']=='train':expected='train'
    else:
        if j['arm']not in ('baseline','candidate'):raise ValueError('Arm differs')
        if j['mode']=='quality':
            if j['split']not in ('train','calibration','development'):raise ValueError('Split differs')
            expected=j['arm']+'-'+j['split']
        elif j['mode']in ('cold','cost'):
            if j['menu_size']not in (2,4,8):raise ValueError('Menu size differs')
            expected=f"{j['arm']}-cost-{j['menu_size']}"
            if j['mode']=='cold':
                if type(j['trial_index'])is not int or j['trial_index']not in range(3):raise ValueError('Cold trial differs')
                expected=f"{j['arm']}-cold-{j['menu_size']}-{j['trial_index']}"
        else:raise ValueError('Mode differs')
    if jobpath.name!=expected+'.job.json'or output.name!=expected+'.json':raise ValueError('Worker names differ')
    write(jobpath.with_suffix('.started.json'),{'plan_sha256':sha(STUDY/'plan.json')})
    import torch
    torch.set_num_threads(1);torch.set_num_interop_threads(1)
    if j['mode']=='train':result=train(p,run);write(output,{'training_sha256':sha(run/'training.json'),'steps':result['steps']});return
    threshold=0.
    if not(j['mode']=='quality'and j['split']=='calibration'):
        saved=read(run/(j['arm']+'-calibration.json'))
        if saved['plan_sha256']!=sha(STUDY/'plan.json')or saved['arm']!=j['arm']:raise ValueError('CAL binding differs')
        threshold=cutoff(split_cases('calibration'),saved['rows'])
    path=p['initial_path']if j['arm']=='baseline'else candidate_path(run)
    started=time.perf_counter_ns();scorer=Scorer(path,p);scorer.sync();load=(time.perf_counter_ns()-started)/1e6
    r={'arm':j['arm'],'plan_sha256':sha(STUDY/'plan.json'),'mode':j['mode'],'threshold':threshold,'load_ms':load,'description':scorer.describe()}
    def timed(fixture):
        scorer.sync();t=time.perf_counter_ns();handler(scorer,fixture,threshold);scorer.sync();end=time.perf_counter_ns();return (end-t)/1e6,end
    if j['mode']=='quality':
        cases=split_cases(j['split']);r['rows']=[{'id':c['id'],'scores':scorer.score(c['request'],c['options'])}for c in cases];scorer.sync()
        if j['split']!='calibration':r['quality']=metrics(cases,r['rows'],threshold)
    else:
        fs,pool=fixtures();n=j['menu_size'];fixture=fs[str(n)];first,end=timed(fixture)
        r.update(menu_size=n,first_whole_handler_ms=first,launch_to_first_response_ms=(end-j['launch_ns'])/1e6)
        if j['mode']=='cost':
            values={k:[]for k in ['warm_empty_menu','repeated','one_changed','all_changed','pressure_revisit']}
            one={'request':fixture['request'],'options':fixture['options'][:-1]+[pool[n]]};changed={'request':fixture['request'],'options':pool[n:2*n]}
            for _ in range(30):
                scorer.clear();values['warm_empty_menu'].append(timed(fixture)[0]);values['repeated'].append(timed(fixture)[0])
                scorer.clear();timed(fixture);values['one_changed'].append(timed(one)[0])
                scorer.clear();timed(fixture);values['all_changed'].append(timed(changed)[0])
                scorer.clear()
                # Complete native two-tool menus keep the final pressure chunk valid.
                for offset in range(0,20,2):timed({'request':fixture['request'],'options':pool[offset:offset+2]})
                values['pressure_revisit'].append(timed(fixture)[0])
            r['timings_ms']=values;r['summary_ms']={k:quantiles(v)for k,v in values.items()}
    r['peak_process_rss_bytes']=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss;check();write(output,r)


def run(output):
    p=check();output=Path(output).resolve()
    if output.parent!=RUNS.resolve():raise ValueError('Run scope differs')
    output.mkdir(parents=True,exist_ok=False);start=time.perf_counter();stages=[]
    write(output/'freeze.json',{'plan_sha256':sha(STUDY/'plan.json'),'plan':p})
    def child(name,job):
        check();remaining=3600-(time.perf_counter()-start)
        if remaining<=0:raise TimeoutError('Whole experiment3600s')
        job={**job,'run_dir':str(output),'plan_sha256':sha(STUDY/'plan.json'),'launch_ns':time.perf_counter_ns()}
        jp=output/(name+'.job.json');op=output/(name+'.json');write(jp,job)
        proc=subprocess.run([sys.executable,'-m','yus.satisfaction_training','--worker',str(jp),'--output',str(op)],cwd=ROOT,
            env={**os.environ,'HF_HUB_OFFLINE':'1','TRANSFORMERS_OFFLINE':'1','PYTHONHASHSEED':'87','OMP_NUM_THREADS':'1','MKL_NUM_THREADS':'1'},
            capture_output=True,text=True,timeout=min(600 if job['mode']=='train' else 180,remaining))
        (output/(name+'.log')).write_text(proc.stdout+'\n'+proc.stderr)
        if proc.returncode or not op.exists():raise RuntimeError(name+' failed; no automatic retry')
        stages.append(name);check();return read(op)
    try:
        results={}
        for arm in ('baseline','candidate'):
            if arm=='candidate':child('train',{'mode':'train'})
            cal=child(arm+'-calibration',{'mode':'quality','split':'calibration','arm':arm});threshold=cutoff(split_cases('calibration'),cal['rows'])
            write(output/(arm+'-profile.json'),{'threshold':threshold,'calibration_sha256':sha(output/(arm+'-calibration.json')),'arm':arm})
            dev=child(arm+'-development',{'mode':'quality','split':'development','arm':arm})
            fit=child(arm+'-train',{'mode':'quality','split':'train','arm':arm})
            results[arm]={'threshold':threshold,'calibration':metrics(split_cases('calibration'),cal['rows'],threshold),'development':dev['quality'],'fitting':fit['quality'],
                'fitting_pair_loss':fitted_pair_loss(split_cases('train'),fit['rows']),
                'quality_gates':quality_gates(dev['quality']),'quality_peak_rss_bytes':max(cal['peak_process_rss_bytes'],dev['peak_process_rss_bytes'],fit['peak_process_rss_bytes'])}
        for arm in ('baseline','candidate'):
            cost={}
            for n in (2,4,8):
                cold=[child(f'{arm}-cold-{n}-{i}',{'mode':'cold','arm':arm,'menu_size':n,'trial_index':i})for i in range(3)]
                warm=child(f'{arm}-cost-{n}',{'mode':'cost','arm':arm,'menu_size':n})
                cost[str(n)]={'cold':cold,'warm':warm,'fresh_first_ms':quantiles([r['first_whole_handler_ms']for r in cold]),'launch_first_ms':quantiles([r['launch_to_first_response_ms']for r in cold])}
            r=results[arm];r['cost']=cost
            directory=Path(p['initial_path'])if arm=='baseline'else candidate_path(output)
            r['checkpoint_bytes']=(directory/'model.safetensors').stat().st_size
            r['profile_bytes']=(output/(arm+'-profile.json')).stat().st_size
            paths=[ROOT/f for f in p['model_assets_sha256']]if arm=='baseline'else [directory/f for f in read(output/'training.json')['encoder_files_sha256']]
            r['artifact_bytes']=sum(f.stat().st_size for f in paths)
            r['peak_process_rss_bytes']=max([r['quality_peak_rss_bytes']]+[x['peak_process_rss_bytes']for c in cost.values()for x in [*c['cold'],c['warm']]])
            r['cost_gates']={'weights100MB':r['checkpoint_bytes']+r['profile_bytes']<=100000000,'rss1GB':r['peak_process_rss_bytes']<=1000000000,
                'fresh_first100ms':all(c['fresh_first_ms']['p95']<=100 for c in cost.values()),'repeated20ms':all(c['warm']['summary_ms']['repeated']['p95']<=20 for c in cost.values()),
                **{k+'100ms':all(c['warm']['summary_ms'][k]['p95']<=100 for c in cost.values())for k in ['warm_empty_menu','one_changed','all_changed','pressure_revisit']}}
        a=results['candidate']['development']['counts'];b=results['baseline']['development']['counts']
        relative={k:a[k]>=b[k]for k in ['forced_correct','correct_accepted']};relative.update({k:a[k]<=b[k]for k in ['wrong_supported_accepted','known_none_accepted']})
        relative['strict_useful_gain']=a['correct_accepted']>b['correct_accepted']
        passed=all([*results['candidate']['quality_gates'].values(),*results['candidate']['cost_gates'].values(),*relative.values()])
        if time.perf_counter()-start>3600:raise TimeoutError('Final3600s wall budget')
        report={'status':'small_pilot_passed_not_promoted'if passed else 'candidate_rejected','plan_sha256':sha(STUDY/'plan.json'),'results':results,'relative_gates':relative,
            'training':read(output/'training.json'),'stages':stages,'elapsed_seconds':time.perf_counter()-start,
            'limits':['Small64fitting/16CAL/16DEV source-controlled AI-reviewed seed','No fresh confirmation/general reliability claim','No oldheldout or uncertaintyprobes scored','Sequential timing;launch includes researchguards/imports','Resource8toolmenus notsemanticquality evidence','No default/runtime promotion']}
        check();write(output/'report.json',report);return report
    except BaseException as exc:
        write(output/'failure.json',{'status':'failed_no_retry','error':repr(exc),'stages':stages,'elapsed_seconds':time.perf_counter()-start});raise

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--worker');p.add_argument('--tokens',action='store_true');p.add_argument('--output',required=True);a=p.parse_args()
    if a.tokens:token_audit(a.output)
    elif a.worker:worker(a.worker,a.output)
    else:run(a.output)
