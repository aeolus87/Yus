"""One frozen learned-reader transfer arm; original two arms are read-only."""
import argparse
from collections import OrderedDict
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

from .joint_pair_pilot import (read, sha, write, validate_cases, calibrate, metrics,
                               quality_gates, quantiles, handler, build_fixtures, text)
ROOT=Path(__file__).resolve().parents[2]
STUDY=ROOT/'research/joint-pair-trained-v1'
DATA=ROOT/'research/joint-pair-v1'
OUTPUT=ROOT/'benchmarks/runs/joint-pair-trained-v1'


def check(token_only=False):
    plan=read(STUDY/'plan.json');approval=read(STUDY/('token-review.json' if token_only else 'execution-review.json'))
    expected='approved_trained_reader_tokenizers_only' if token_only else 'approved_exact_trained_reader_transfer_once'
    if approval.get('status')!=expected or approval.get('plan_sha256')!=sha(STUDY/'plan.json'):
        raise ValueError('Exact independent clearance required')
    for group in ('files_sha256','code_sha256','model_assets_sha256'):
        if not plan[group]:raise ValueError('Empty frozen binding group')
        for p,h in plan[group].items():
            if sha(ROOT/p)!=h:raise ValueError('Frozen binding changed: '+p)
    if plan['code_sha256'].get('src/yus/trained_pair_pilot.py')!=sha(__file__):raise ValueError('Executable unbound')
    for k,v in plan['packages'].items():
        if importlib.metadata.version(k)!=v:raise ValueError('Package changed')
    if plan['model_path']!='benchmarks/runs/contrastive-v1b/encoder' or plan['jobs']!=14:
        raise ValueError('Unexpected checkpoint/schedule')
    if not token_only and approval.get('token_audit_sha256')!=sha(STUDY/'token-audit.json'):
        raise ValueError('Tokenizer audit not approved')
    return plan


def tokens(output):
    p=check(True);output=Path(output)
    if output.exists():raise ValueError('Existing audit')
    write(output.with_suffix('.started.json'),{'plan_sha256':sha(STUDY/'plan.json')})
    from transformers import AutoTokenizer
    tok=AutoTokenizer.from_pretrained(ROOT/p['model_path'],local_files_only=True,trust_remote_code=False)
    rows=[]
    for split in ('calibration','development'):
        cases=read(DATA/(split+'.json'))['cases'];validate_cases(cases)
        for c in cases:
            q=len(tok(c['request'],truncation=False)['input_ids'])
            lengths=[len(tok(o['text'],truncation=False)['input_ids'])for o in c['options']]
            if q>128 or max(lengths)>256:raise ValueError('Whole-input overflow')
            rows.append({'id':c['id'],'split':split,'request_tokens':q,'tool_tokens':lengths})
    check(True);write(output,{'status':'qualified_tokenizer_only_no_model','plan_sha256':sha(STUDY/'plan.json'),'rows':rows})


class TrainedScorer:
    def __init__(self,plan):
        from sentence_transformers import SentenceTransformer
        from .fresh256_runtime import FreshRouter
        import torch
        self.torch=torch
        self.model=SentenceTransformer(str(ROOT/plan['model_path']),local_files_only=True,trust_remote_code=False,device='mps').float().eval()
        if self.model.max_seq_length!=256:raise ValueError('Native trained wrapper must be256')
        if sum(p.numel()for p in self.model.parameters())!=22713216:raise ValueError('Encoder shape changed')
        if sum(p.numel()*p.element_size()for p in self.model.parameters())!=90852864:raise ValueError('Expected FP32 parameter bytes')
        self.router=FreshRouter(plan['protocol_sha256'],capacity=8,_backend=self)
    def validate_tokens(self,value,limit):
        text(value)
        if len(self.model.tokenizer(value,truncation=False)['input_ids'])>limit:raise ValueError('Overflow')
    def encode(self,values):
        return self.model.encode(values,batch_size=8,normalize_embeddings=True,show_progress_bar=False,convert_to_numpy=True)
    def score(self,request,options):return self.router.score(request,options)
    def clear(self):self.router.clear_cache()
    def sync(self):self.torch.mps.synchronize()
    def describe(self):
        return {'parameters':sum(p.numel()for p in self.model.parameters()),'parameter_bytes':sum(p.numel()*p.element_size()for p in self.model.parameters()),
                'model':'Yus contrastive-v1b encoder-only transfer','fixed_banking_head':False,'prefix':None,'native_max_tokens':self.model.max_seq_length,'cache_capacity':8}


def worker(jobpath,output):
    plan=check();jobpath=Path(jobpath);output=Path(output);j=read(jobpath);rd=Path(j['run_dir']).resolve()
    if rd.parent!=OUTPUT.resolve() or jobpath.resolve().parent!=rd or output.resolve().parent!=rd:raise ValueError('Worker scope differs')
    if j['plan_sha256']!=sha(STUDY/'plan.json'):raise ValueError('Job plan differs')
    cal=read(DATA/'calibration.json')['cases'];validate_cases(cal)
    if j['mode']=='quality':
        if j['split'] not in ('calibration','development'):raise ValueError('Invalid split')
        name='yus-'+j['split'];payload=read(DATA/(j['split']+'.json'))['cases'];validate_cases(payload)
    elif j['mode'] in ('cold','cost'):
        n=j['menu_size']
        if n not in (2,4,8):raise ValueError('Invalid menu size')
        name=f'yus-cost-{n}'
        if j['mode']=='cold':
            i=j['trial_index']
            if type(i)is not int or i not in range(3):raise ValueError('Invalid cold trial')
            name=f'yus-cold-{n}-{i}'
        payload=build_fixtures(cal,read(DATA/'cost-pool.json'))
    else:raise ValueError('Invalid mode')
    if jobpath.name!=name+'.job.json' or output.name!=name+'.json' or output.exists():raise ValueError('Invalid output/retry')
    marker=jobpath.with_suffix('.started.json');write(marker,{'plan_sha256':sha(STUDY/'plan.json')})
    threshold=0.
    if name!='yus-calibration':
        saved=read(rd/'yus-calibration.json')
        if saved['plan_sha256']!=sha(STUDY/'plan.json'):raise ValueError('Calibration differs')
        threshold=calibrate(cal,saved['rows'])
    import torch
    torch.set_num_threads(1);torch.set_num_interop_threads(1)
    t=time.perf_counter_ns();scorer=TrainedScorer(plan);scorer.sync();load=(time.perf_counter_ns()-t)/1e6
    r={'plan_sha256':sha(STUDY/'plan.json'),'mode':j['mode'],'load_ms':load,'threshold':threshold,'description':scorer.describe()}
    def timed(fixture):
        scorer.sync();t=time.perf_counter_ns();encoded=handler(scorer,fixture,threshold);scorer.sync();end=time.perf_counter_ns()
        return (end-t)/1e6,end
    if j['mode']=='quality':
        r['rows']=[{'id':c['id'],'scores':scorer.score(c['request'],c['options'])}for c in payload];scorer.sync()
        r['quality']=metrics(payload,r['rows'],threshold) if j['split']=='development' else None
    else:
        fixtures,options=payload;fixture=fixtures[str(n)];first,end=timed(fixture)
        r.update(menu_size=n,first_whole_handler_ms=first,launch_to_first_response_ms=(end-j['launch_ns'])/1e6)
        if j['mode']=='cost':
            one={'request':fixture['request'],'options':fixture['options'][:-1]+[options[n]]}
            changed={'request':fixture['request'],'options':options[n:2*n]}
            values={k:[]for k in ('warm_empty_menu','repeated','one_changed','all_changed','pressure_revisit')}
            for _ in range(30):
                scorer.clear();values['warm_empty_menu'].append(timed(fixture)[0]);values['repeated'].append(timed(fixture)[0])
                scorer.clear();timed(fixture);values['one_changed'].append(timed(one)[0])
                scorer.clear();timed(fixture);values['all_changed'].append(timed(changed)[0])
                scorer.clear()
                for offset in range(0,16,n):timed({'request':fixture['request'],'options':options[offset:offset+n]})
                values['pressure_revisit'].append(timed(fixture)[0])
            r['timings_ms']=values;r['summary_ms']={k:quantiles(v)for k,v in values.items()}
    r['peak_process_rss_bytes']=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    check();write(output,r)


def run(output):
    plan=check();output=Path(output).resolve()
    if output.parent!=OUTPUT.resolve():raise ValueError('Run scope differs')
    output.mkdir(parents=True,exist_ok=False);start=time.perf_counter();stages=[]
    write(output/'freeze.json',{'plan':plan,'plan_sha256':sha(STUDY/'plan.json')})
    def child(name,job):
        check();remaining=3600-(time.perf_counter()-start)
        if remaining<=0:raise TimeoutError('Wall budget')
        job={**job,'run_dir':str(output),'plan_sha256':sha(STUDY/'plan.json'),'launch_ns':time.perf_counter_ns()}
        jp=output/(name+'.job.json');op=output/(name+'.json');write(jp,job)
        r=subprocess.run([sys.executable,'-m','yus.trained_pair_pilot','--worker',str(jp),'--output',str(op)],cwd=ROOT,
            env={**os.environ,'HF_HUB_OFFLINE':'1','TRANSFORMERS_OFFLINE':'1','PYTHONHASHSEED':'87','OMP_NUM_THREADS':'1','MKL_NUM_THREADS':'1'},capture_output=True,text=True,timeout=min(180,remaining))
        (output/(name+'.log')).write_text(r.stdout+'\n'+r.stderr)
        if r.returncode or not op.exists():raise RuntimeError(name+' failed; no automatic retry')
        stages.append(name);check();return read(op)
    try:
        cal=child('yus-calibration',{'mode':'quality','split':'calibration'});cases=read(DATA/'calibration.json')['cases'];cut=calibrate(cases,cal['rows'])
        write(output/'profile.json',{'threshold':cut,'calibration_sha256':sha(output/'yus-calibration.json'),'scope':'raw-text learned encoder transfer, not banking classifier'})
        dev=child('yus-development',{'mode':'quality','split':'development'});cost={}
        for n in (2,4,8):
            cold=[child(f'yus-cold-{n}-{i}',{'mode':'cold','menu_size':n,'trial_index':i})for i in range(3)]
            warm=child(f'yus-cost-{n}',{'mode':'cost','menu_size':n});cost[str(n)]={'cold':cold,'warm':warm,'fresh_first_ms':quantiles([r['first_whole_handler_ms']for r in cold]),'launch_first_ms':quantiles([r['launch_to_first_response_ms']for r in cold])}
        rss=max([cal['peak_process_rss_bytes'],dev['peak_process_rss_bytes']]+[r['peak_process_rss_bytes']for c in cost.values()for r in [*c['cold'],c['warm']]])
        weights=(ROOT/plan['model_path']/'model.safetensors').stat().st_size
        gates={'weights100MB':weights+(output/'profile.json').stat().st_size<=100000000,'rss1GB':rss<=1000000000,
               'fresh_first100ms':all(c['fresh_first_ms']['p95']<=100 for c in cost.values()),'repeated20ms':all(c['warm']['summary_ms']['repeated']['p95']<=20 for c in cost.values()),
               **{k+'100ms':all(c['warm']['summary_ms'][k]['p95']<=100 for c in cost.values())for k in ['warm_empty_menu','one_changed','all_changed','pressure_revisit']}}
        qg=quality_gates(dev['quality']);old=read(DATA/'execution/report.json')['results']
        if time.perf_counter()-start>3600:raise TimeoutError('Final wall budget')
        result={'status':'candidate_rejected' if not all([*gates.values(),*qg.values()]) else 'transfer_screen_passed_not_promoted','stages':stages,'elapsed_seconds':time.perf_counter()-start,
                'threshold':cut,'calibration_quality':metrics(cases,cal['rows'],cut),'quality':dev['quality'],'quality_gates':qg,'cost':cost,'cost_gates':gates,'peak_process_rss_bytes':rss,
                'checkpoint_bytes':weights,'artifact_bytes':sum((ROOT/f).stat().st_size for f in plan['model_assets_sha256']),
                'prior_two_arms':{k:{'quality':v['quality'],'cost':{n:{'fresh_first_ms':c['fresh_first_ms'],'repeated_p95_ms':c['warm']['summary_ms']['repeated']['p95']}for n,c in v['cost'].items()},'artifact_bytes':v['artifact_bytes']}for k,v in old.items()},
                'limits':['Inspected diagnostic examples, no fresh validation','Yus trained encoder transfer only; native banking instruction/head/gate excluded','Prior two arms not rerun; timing is sequential observational','No oldheldout, training, cutoffsearch or promotion']}
        result['limits']+=['Research vector cache8, not production256','Python whole-handler, not HTTP latency','Launch-to-first includes exact guard hashing and imports']
        check();write(output/'report.json',result);return result
    except BaseException as e:
        write(output/'failure.json',{'error':repr(e),'stages':stages,'elapsed_seconds':time.perf_counter()-start,'status':'failed_no_retry'});raise

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--worker');p.add_argument('--tokens',action='store_true');p.add_argument('--output',required=True);a=p.parse_args()
    if a.tokens:tokens(a.output)
    elif a.worker:worker(a.worker,a.output)
    else:run(a.output)
