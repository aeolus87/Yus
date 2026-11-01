"""Small fail-closed experiment runner. No protected-final stage or promotion."""
import argparse
from collections import defaultdict
from datetime import datetime, timezone
import hashlib
import importlib.metadata
import json
import math
from pathlib import Path
import subprocess
import sys
import time
from types import SimpleNamespace

from .runtime import MODEL, REVISION, normalize_options, decide_from_scores

SPLITS=('train','development','calibration','evaluation')
CODE=('experiment_pipeline.py','experiment_worker.py','runtime.py','models.py')
PACKAGES=('torch','transformers','sentence-transformers','safetensors')
PROTECTED=Path('benchmarks/challenges/tiny-nli-v1-confirmation.json').resolve()

def read(path):return json.loads(Path(path).read_text())
def sha(path):return hashlib.sha256(Path(path).read_bytes()).hexdigest()
def write(path,value):
    with Path(path).open('x') as f:json.dump(value,f,indent=2,allow_nan=False);f.write('\n')
def canonical(text):
    import unicodedata
    return ' '.join(unicodedata.normalize('NFKC',text).casefold().split())

class GateFailure(Exception):
    def __init__(self,issues):
        self.issues=issues;counts=defaultdict(int)
        for entry in issues:counts[entry['code']]+=1
        super().__init__('Prerequisites failed: '+', '.join(f'{code} ({n})' for code,n in sorted(counts.items())))

def issue(code,message):return {'code':code,'message':message}

def input_path(value):
    path=Path(value).resolve()
    if path==PROTECTED or path.name=='tiny-nli-v1-confirmation.json':
        raise GateFailure([issue('protected_input','This runner does not open the protected 300-case confirmation.')])
    return path

def validate_config(config):
    required={'schema_version','name','dataset','qualification','device','minimum_cases','training','gates'}
    if set(config)!=required or config['schema_version']!=1:raise ValueError('Unknown/missing config fields or schema version')
    if not isinstance(config['name'],str) or not config['name'].strip():raise ValueError('Experiment name required')
    if config['device'] not in ('cpu','mps'):raise ValueError('Only CPU/MPS devices supported')
    if set(config['minimum_cases'])!=set(SPLITS) or any(type(v)!=int or v<2 for v in config['minimum_cases'].values()):raise ValueError('Declare >=2 cases per split')
    train=config['training']
    if set(train)!={'seed','steps','batch_cases','lr','weight_decay','max_seconds'}:raise ValueError('Training fields differ')
    if any(type(train[k])!=int or train[k]<1 for k in ['steps','batch_cases','max_seconds']) or type(train['seed'])!=int:raise ValueError('Invalid integer training settings')
    if not 0<float(train['lr'])<=.01 or not 0<=float(train['weight_decay'])<=1:raise ValueError('Invalid optimizer settings')
    g=config['gates']
    if set(g)!={'forced_min','useful_min','unsupported_max','wrong_supported_max','p95_ms_max','weight_bytes_max','rss_bytes_max'}:raise ValueError('Gate fields differ')
    if any(not isinstance(v,(float,int)) or isinstance(v,bool) or not math.isfinite(v) for v in g.values()):raise ValueError('Finite numeric gates required')
    if any(not 0<=g[k]<=1 for k in ['forced_min','useful_min','unsupported_max','wrong_supported_max']) or any(g[k]<=0 for k in ['p95_ms_max','weight_bytes_max','rss_bytes_max']):raise ValueError('Invalid gates')
    if g['forced_min']<.9 or g['useful_min']<.85 or g['unsupported_max']>.05 or g['wrong_supported_max']>.05 or g['p95_ms_max']>20 or g['weight_bytes_max']>100_000_000 or g['rss_bytes_max']>1_000_000_000:raise ValueError('Config cannot silently relax the current quality/resource contract')

def validate_data(config):
    """Audit schema/lineage/qualification without loading model weights."""
    dataset_path=input_path(config['dataset']);qualification_path=input_path(config['qualification'])
    data=read(dataset_path);qualification=read(qualification_path);issues=[]
    if qualification.get('status') not in ('qualified','provisionally_qualified') or not qualification.get('gates') or not all(v is True for v in qualification['gates'].values()):
        issues.append(issue('qualification_failed','Source/label qualification has not passed; corrected seed labels do not override it.'))
    if qualification.get('dataset_sha256')!=sha(dataset_path):issues.append(issue('qualification_binding','Qualification must bind this exact dataset with dataset_sha256.'))
    if data.get('language')!='en' or not data.get('label_policy') or data.get('annotation_status') not in ('human-reviewed','AI-reviewed-provisional'):
        issues.append(issue('label_contract','Declare English scope, full-valid-set label policy and human/provisional-AI review status.'))
    licenses=data.get('licenses',{})
    if not isinstance(licenses,dict) or not licenses or any(not isinstance(v,str) or not v.strip() for v in licenses.values()):issues.append(issue('licenses','Declare source license/attribution references.'))
    cases=data.get('cases');parts={s:[] for s in SPLITS};seen_ids=set();seen_requests={};lineages={};sources=set()
    if not isinstance(cases,list) or not cases:issues.append(issue('empty_dataset','Nonempty cases list required.'));cases=[]
    for c in cases:
        try:
            key=c['id'];request=c['request'];options=normalize_options(c['options']);valid=c['valid_option_ids'];split=c.get('split')
            if not isinstance(key,str) or not key or key in seen_ids:raise ValueError('Case IDs must be unique nonempty strings')
            seen_ids.add(key)
            if not isinstance(request,str) or not request.strip() or len(request)>2048:raise ValueError('Invalid request')
            if not isinstance(valid,list) or any(not isinstance(x,str) for x in valid) or len(set(valid))!=len(valid) or not set(valid)<={o.id for o in options}:raise ValueError('Full valid_option_ids required; empty and multiple sets allowed')
            if split not in SPLITS:raise ValueError('Missing/invalid explicit split')
            provenance=c['provenance'];source=provenance['source'];unit=provenance['source_unit'];family=provenance['lineage_group']
            if not all(isinstance(v,str) and v.strip() for v in (source,unit,family)) or source not in licenses:raise ValueError('Source/unit/family and license reference required')
            sources.add(source)
            groups=[('source_unit',unit),('lineage',family)]
            for field in ('api_family_key','edit_lineage','paraphrase_group','twin_group'):
                if provenance.get(field):groups.append((field,provenance[field]))
            for group in groups:
                if not isinstance(group[1],str):raise ValueError('Lineage keys must be strings')
                if group in lineages and lineages[group]!=split:issues.append(issue('split_leakage',f'{key}: {group[0]} crosses splits.'))
                lineages[group]=split
            normalized=canonical(request)
            if normalized in seen_requests and seen_requests[normalized]!=split:issues.append(issue('request_overlap',f'{key}: normalized request crosses splits.'))
            seen_requests[normalized]=split;parts[split].append(c)
        except (KeyError,TypeError,ValueError) as exc:issues.append(issue('case_schema',f'{c.get("id","unknown") if isinstance(c,dict) else "unknown"}: {exc}'))
    for split,rows in parts.items():
        if len(rows)<config['minimum_cases'][split]:issues.append(issue('split_count',f'{split}: {len(rows)} cases, need {config["minimum_cases"][split]}.'))
        if not any(c['valid_option_ids'] for c in rows) or not any(not c['valid_option_ids'] for c in rows):issues.append(issue('split_support',f'{split}: both supported and no-match cases required.'))
    result={'issues':issues,'counts':{s:len(rows) for s,rows in parts.items()},'annotation_status':data.get('annotation_status'),
            'qualification_status':qualification.get('status'),'dataset_sha256':sha(dataset_path),'qualification_sha256':sha(qualification_path),
            'note':'License/language/review declarations are checked, not certified as true; upstream source audit remains necessary.'}
    return result,parts

def token_audit(parts):
    from transformers import AutoTokenizer
    snapshot=Path.home()/'.cache/huggingface/hub/models--sentence-transformers--all-MiniLM-L6-v2/snapshots'/REVISION
    t=AutoTokenizer.from_pretrained(snapshot,local_files_only=True);maximum={'request':0,'action':0,'prefixed':0}
    for rows in parts.values():
        for c in rows:
            values=t([c['request']]+[o['text'] for o in c['options']],truncation=False)['input_ids'];lengths=list(map(len,values))
            role=t(['request: '+c['request']]+['action: '+o['text'] for o in c['options']],truncation=False)['input_ids']
            if lengths[0]>128 or max(lengths[1:])>48 or max(map(len,role))>256:raise GateFailure([issue('token_limit',f'{c["id"]}: token budget exceeded; no truncation.')])
            maximum={k:max(maximum[k],v) for k,v in {'request':lengths[0],'action':max(lengths[1:]),'prefixed':max(map(len,role))}.items()}
    return {'maximum_tokens':maximum,'truncation':False,'tokenizer_revision':REVISION}

def versions():return {p:importlib.metadata.version(p) for p in PACKAGES}

class Run:
    def __init__(self,path):
        self.path=Path(path).resolve();self.path.mkdir(parents=True,exist_ok=False);self.started=time.perf_counter();self.stages=[]
    def stage(self,name,fn):
        write(self.path/f'{name}.started.json',{'started_utc':datetime.now(timezone.utc).isoformat()})
        tick=time.perf_counter()
        try:
            result=fn();write(self.path/f'{name}.json',result);self.stages.append({'stage':name,'status':'passed','seconds':time.perf_counter()-tick});return result
        except Exception as exc:
            detail={'stage':name,'error':type(exc).__name__,'message':str(exc),'issues':getattr(exc,'issues',[]),'seconds':time.perf_counter()-tick}
            write(self.path/f'{name}.failed.json',detail);self.stages.append({'stage':name,'status':'blocked' if isinstance(exc,GateFailure) else 'failed','seconds':detail['seconds']});raise
    def finish(self,status,**extra):
        report={'status':status,'stages':self.stages,'wall_seconds':time.perf_counter()-self.started,'automatic_promotion':False,
                'protected_confirmation_opened':False,**extra};write(self.path/'report.json',report);return report

def freeze(run,paths):
    snapshot=Path.home()/'.cache/huggingface/hub/models--sentence-transformers--all-MiniLM-L6-v2/snapshots'/REVISION
    required=('model.safetensors','config.json','tokenizer.json','tokenizer_config.json','modules.json','1_Pooling/config.json')
    if any(not (snapshot/name).is_file() for name in required):raise ValueError('Pinned local model assets incomplete; no automatic downloads')
    files=[*map(Path,paths),*(Path(__file__).parent/n for n in CODE),*(p for p in snapshot.rglob('*') if p.is_file())]
    manifest={'model':MODEL,'revision':REVISION,'files':{str(p.resolve()):sha(p) for p in files},'packages':versions(),
              'policy':'One fixed final-step candidate; calibration separate; evaluation scoring requires development gates; no protected-final stage.'}
    return manifest

def check_freeze(run):
    f=read(run.path/'freeze.json')
    if f['packages']!=versions() or any(not Path(p).is_file() or sha(p)!=v for p,v in f['files'].items()):raise ValueError('Frozen inputs/code/assets/packages changed; start a new reviewed run')
    if (run.path/'candidate-binding.json').exists():
        binding=read(run.path/'candidate-binding.json')
        if any(not Path(p).is_file() or sha(p)!=value for p,value in binding['files'].items()) or sha(run.path/'train.json')!=binding['train_record_sha256']:raise ValueError('Trained candidate checkpoint changed after sealing')
    if (run.path/'smoke-binding.json').exists():
        if any(not Path(p).is_file() or sha(p)!=value for p,value in read(run.path/'smoke-binding.json')['files'].items()):raise ValueError('Artificial checkpoint changed after sealing')

def bind_candidate(run):
    directory=run.path/'train-artifacts'
    binding={'files':{str(directory/name):sha(directory/name) for name in ('weights.safetensors','manifest.json')},
             'train_record_sha256':sha(run.path/'train.json')}
    return binding

def worker(run,name,job,timeout):
    check_freeze(run);job={**job,'artifact_dir':str(run.path/(name+'-artifacts'))};jobpath=run.path/(name+'.job.json');output=run.path/(name+'.worker.json');write(jobpath,job)
    with (run.path/(name+'.log')).open('x') as log:
        process=subprocess.run([sys.executable,'-m','yus.experiment_worker','--job',str(jobpath),'--output',str(output)],stdout=log,stderr=log,timeout=timeout,check=False)
    check_freeze(run)
    if process.returncode or not output.exists():raise RuntimeError(f'{name} worker failed; inspect {name}.worker.json and {name}.log')
    record=read(output)
    if record.get('status')!='ok':raise RuntimeError(f'{name}: {record.get("error","worker status failed")}')
    return record

def threshold(cases,rows):
    checked=score_rows(cases,rows);values=sorted(max(checked[c['id']].values()) for c in cases if c['valid_option_ids'])
    if not values:raise ValueError('Calibration needs supported cases')
    return values[len(values)-math.ceil(.95*len(values))]

def score_rows(cases,rows):
    if len(rows)!=len(cases) or len({r['id'] for r in rows})!=len(rows) or {r['id'] for r in rows}!={c['id'] for c in cases}:raise ValueError('Score coverage differs')
    by={r['id']:r['scores'] for r in rows}
    for c in cases:
        scores=by[c['id']]
        if set(scores)!={o['id'] for o in c['options']} or any(not isinstance(v,(int,float)) or isinstance(v,bool) or not math.isfinite(v) for v in scores.values()):raise ValueError('Invalid scores/current IDs')
    return by

def metrics(cases,rows,cut):
    by=score_rows(cases,rows);m={'supported':0,'none':0,'forced_correct':0,'correct_accepted':0,'wrong_supported_accepted':0,'unsupported_accepted':0,'supported_abstained':0}
    for c in cases:
        d=decide_from_scores(c['options'],[by[c['id']][o['id']] for o in c['options']],SimpleNamespace(threshold=cut,scope='Experiment only'))
        valid=c['valid_option_ids']
        if valid:
            m['supported']+=1;m['forced_correct']+=d.forced_choice_id in valid;m['correct_accepted']+=d.choice_id in valid
            m['wrong_supported_accepted']+=d.choice_id is not None and d.choice_id not in valid;m['supported_abstained']+=d.choice_id is None
        else:m['none']+=1;m['unsupported_accepted']+=d.choice_id is not None
    return m

def quantile(values,q=.95):
    values=sorted(values)
    if not values:raise ValueError('No timing observations')
    at=(len(values)-1)*q;lo=math.floor(at);hi=math.ceil(at);return values[lo]+(values[hi]-values[lo])*(at-lo)

def gates(m,record,spec):
    if not m['supported'] or not m['none']:raise ValueError('Both supported/no-match evaluation required')
    return {'forced':m['forced_correct']/m['supported']>=spec['forced_min'],'useful':m['correct_accepted']/m['supported']>=spec['useful_min'],
            'unsupported':m['unsupported_accepted']/m['none']<=spec['unsupported_max'],'wrong_supported':m['wrong_supported_accepted']/m['supported']<=spec['wrong_supported_max'],
            'first_pass_latency':quantile([t['seconds']*1000 for t in record['first_pass_handler_timings']])<=spec['p95_ms_max'],
            'cached_latency':quantile([t['seconds']*1000 for t in record['cached_handler_timings']])<=spec['p95_ms_max'],
            'changed_options_latency':quantile([t['seconds']*1000 for t in record['changed_options_handler_timings']])<=spec['p95_ms_max'],
            'weights':max(record['total_parameter_bytes'],record['serialized_weights_bytes'])<=spec['weight_bytes_max'],
            'rss':record['process_peak_rss_bytes']<=spec['rss_bytes_max']}

def comparison_gates(candidate,baseline):
    return {'no_supported_ranking_regression':candidate['forced_correct']>=baseline['forced_correct'],
            'no_useful_coverage_regression':candidate['correct_accepted']>=baseline['correct_accepted'],
            'no_supported_wrong_acceptance_regression':candidate['wrong_supported_accepted']<=baseline['wrong_supported_accepted'],
            'unsupported_acceptance_improved':candidate['unsupported_accepted']<baseline['unsupported_accepted']}

def visible(cases):return [{k:c[k] for k in ('id','request','options','valid_option_ids')} for c in cases]

def mechanism_smoke(run,device,remaining):
    from .experiment_worker import ARTIFICIAL_CASES
    record=run.stage('smoke',lambda:worker(run,'smoke',{'mode':'smoke','device':device},remaining()))
    required=('finite_gradients','encoder_weight_changed','full_encoder_training','token_limits_no_truncation','reload_score_equivalence')
    if any(record.get('checks',{}).get(k) is not True for k in required):raise ValueError('Incomplete artificial mechanism checks')
    directory=run.path/'smoke-artifacts'
    run.stage('smoke-binding',lambda:{'files':{str(directory/n):sha(directory/n) for n in ('weights.safetensors','manifest.json')}})
    checks=dict(record['checks'])
    for backend in ('baseline','candidate'):
        name='smoke-score-'+backend;job={'mode':'score','device':device,'cases':ARTIFICIAL_CASES}
        if backend=='candidate':job['candidate_artifact']=str(directory)
        scored=run.stage(name,lambda name=name,job=job:worker(run,name,job,remaining()))
        score_rows(ARTIFICIAL_CASES,scored['scores']);checks['fresh_process_'+backend+'_scoring']=True
    return checks

def execute(config_path,output):
    run=Run(output);evaluation_started=False
    try:
        config_path=input_path(config_path);config=read(config_path);run.stage('config',lambda:validate_config(config) or config)
        parts=None
        def data_stage():
            nonlocal parts
            audit,parts=validate_data(config)
            if audit['issues']:raise GateFailure(audit['issues'])
            return {**audit,'tokens':token_audit(parts)}
        run.stage('data',data_stage);run.stage('freeze',lambda:freeze(run,[config_path,config['dataset'],config['qualification']]))
        deadline=run.started+config['training']['max_seconds']
        def remaining():
            seconds=deadline-time.perf_counter()
            if seconds<=0:raise TimeoutError('Experiment wall budget exhausted')
            return seconds
        mechanism_smoke(run,config['device'],remaining)
        train_job={k:v for k,v in config['training'].items() if k!='max_seconds'}
        run.stage('train',lambda:worker(run,'train',{'mode':'train','device':config['device'],'cases':visible(parts['train']),**train_job},remaining()))
        run.stage('candidate-binding',lambda:bind_candidate(run))
        records={};cuts={};dev_metrics={};candidate=str(run.path/'train-artifacts')
        for backend in ('baseline','candidate'):
            for split in ('calibration','development'):
                name=f'{split}-{backend}';job={'mode':'score','device':config['device'],'cases':visible(parts[split])}
                if backend=='candidate':job['candidate_artifact']=candidate
                records[(backend,split)]=run.stage(name,lambda name=name,job=job:worker(run,name,job,remaining()))
            cuts[backend]=threshold(parts['calibration'],records[(backend,'calibration')]['scores'])
            dev_metrics[backend]=metrics(parts['development'],records[(backend,'development')]['scores'],cuts[backend])
        development_gates=gates(dev_metrics['candidate'],records[('candidate','development')],config['gates'])
        development_gates.update(comparison_gates(dev_metrics['candidate'],dev_metrics['baseline']))
        calibration={'thresholds':cuts,'development_metrics':dev_metrics,'development_gates':development_gates,'retention_rule':'largest cut retaining ceil(.95*n) ALL supported calibration top scores; ties abstain at margin<=1e-7'}
        run.stage('calibration',lambda:calibration)
        if not all(development_gates.values()):return run.finish('candidate_rejected',reason='Development gates failed; evaluation not scored.',evaluation_scored=False,calibration=calibration)
        evaluation={}
        evaluation_started=True
        for backend in ('baseline','candidate'):
            name=f'evaluation-{backend}';job={'mode':'score','device':config['device'],'cases':visible(parts['evaluation'])}
            if backend=='candidate':job['candidate_artifact']=candidate
            record=run.stage(name,lambda name=name,job=job:worker(run,name,job,remaining()))
            evaluation[backend]={'metrics':metrics(parts['evaluation'],record['scores'],cuts[backend])}
            if backend=='candidate':evaluation[backend]['gates']=gates(evaluation[backend]['metrics'],record,config['gates'])
        evaluation['candidate']['gates'].update(comparison_gates(evaluation['candidate']['metrics'],evaluation['baseline']['metrics']))
        passed=all(evaluation['candidate']['gates'].values())
        return run.finish('research_gates_passed' if passed else 'candidate_rejected',evaluation_scored=True,evaluation=evaluation,calibration=calibration,
                          limitations='No automatic promotion or competitor-superiority claim; authored/provisional data limits retained.')
    except Exception as exc:
        return run.finish('blocked' if isinstance(exc,GateFailure) else 'failed',error=type(exc).__name__,reason=str(exc),issues=getattr(exc,'issues',[]),evaluation_scored=evaluation_started,
                          next_action='Repair the named prerequisite; preserve this run and use a new output directory. No fallback or retry performed.')

def smoke(output,device):
    run=Run(output)
    try:
        run.stage('freeze',lambda:freeze(run,[]))
        checks=mechanism_smoke(run,device,lambda:max(.001,300-(time.perf_counter()-run.started)))
        return run.finish('engineering_smoke_passed',checks=checks,candidate_eligible=False,
                          scope='One artificial optimizer step/save/reload mechanism check. No real corpus, benchmark accuracy or promotion.')
    except Exception as exc:return run.finish('failed',error=type(exc).__name__,reason=str(exc),candidate_eligible=False)

def main():
    parser=argparse.ArgumentParser(description=__doc__);parser.add_argument('mode',choices=('run','smoke'));parser.add_argument('--config');parser.add_argument('--output',required=True);parser.add_argument('--device',choices=('cpu','mps'),default='cpu');args=parser.parse_args()
    if args.mode=='run' and not args.config:parser.error('--config required for run')
    result=execute(args.config,args.output) if args.mode=='run' else smoke(args.output,args.device)
    print(json.dumps({'status':result['status'],'report':str(Path(args.output).resolve()/'report.json')}))
    return 0 if result['status'] in ('engineering_smoke_passed','research_gates_passed') else 2

if __name__=='__main__':raise SystemExit(main())
