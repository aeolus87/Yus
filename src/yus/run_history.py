"""SQLite index of public-safe experiment summaries. Never reads datasets/weights."""
from datetime import datetime, timezone
from contextlib import contextmanager
import hashlib
import json
from pathlib import Path
import re
import sqlite3
import threading
import time

REPO=Path(__file__).resolve().parents[2]
DEFAULT_DB=REPO/'benchmarks/runs/run-history.sqlite3'
FINAL={'engineering_smoke_passed','research_gates_passed','blocked','failed','candidate_rejected'}

def now():return datetime.now(timezone.utc).isoformat()
def safe(value):
    text=str(value or '')
    text=re.sub(r'/(?:Users|home|private|tmp|var)/[^\s\"\']+', '[local path]',text)
    return text[:1800]
def load(path):
    if not path.exists():return None
    if path.stat().st_size>3_000_000:raise ValueError('Summary exceeds size limit')
    return json.loads(path.read_text())
def number(value):
    import math
    return value if type(value) in (int,float) and math.isfinite(value) and value>=0 else None
def short_hash(value):return value[:12] if isinstance(value,str) and re.fullmatch('[a-f0-9]{64}',value) else None

def joint_pair_run(directory,repo,report):
    """Project reviewed counts and timings only; never publish request/score rows."""
    results=report['results'];metrics=[];checks={}
    for model,label in [('cosine','Original'),('joint','Tiny joint model')]+([('yus','Trained Yus reader')] if 'yus' in results else []):
        r=results[model]
        for key in ['supported','forced_correct','correct_accepted','supported_refused','known_none_refused','known_none_accepted']:
            metrics.append({'label':label+': '+key.replace('_',' '),'value':r['quality']['counts'][key],'unit':'count'})
        metrics.append({'label':label+': checkpoint','value':r['checkpoint_bytes']/1e6,'unit':'MB'})
        for size,cost in r['cost'].items():
            for title,value in [('first use p95',cost['fresh_first_ms']['p95']),('repeated p95',cost['warm']['summary_ms']['repeated']['p95'])]:
                metrics.append({'label':f'{label}, {size} tools: {title}','value':value,'unit':'ms'})
        checks.update({model+'_'+k:v for k,v in {**r['quality_gates'],**r['cost_gates']}.items()})
    focus='yus' if 'yus' in results else 'joint';title='Trained Yus reader' if focus=='yus' else 'Tiny joint model'
    c=results[focus]['quality']['counts'];freeze=load(directory/'freeze.json') or {}
    stages=[{'name':name,'status':'passed','seconds':None,'started_at':None,'reason':''} for name in report['stages']]
    return {'key':str(directory.relative_to(repo/'benchmarks/runs')),'name':'joint-pair-'+directory.name,
            'kind':'experiment','status':'candidate_rejected' if report['status']=='candidate_rejected' else 'research_gates_passed',
            'started_at':None,'time_basis':'Execution wall duration recorded; no UTC start stored',
            'duration_seconds':number(report['elapsed_seconds']),'reason':'Exploratory joint-pair quality and resource screen; no runtime promotion.',
            'outcome':f"{title}: {c['forced_correct']}/{c['supported']} correct forced choices; {c['correct_accepted']}/{c['supported']} useful accepted; {c['supported_refused']} supported refused.",
            'data_label':'64 independently AI-reviewed requests; 32 development cases','data_version':None,
            'config_version':short_hash(freeze.get('plan_sha256')),'code_version':None,'code_version_kind':'Exact frozen execution plan',
            'model':'Trained Yus reader versus TinyBERT and MiniLM' if focus=='yus' else 'TinyBERT joint scorer versus MiniLM','revision':None,'synthetic':False,'evaluation_scored':True,
            'protected_confirmation_opened':False,'stages':stages,'checks':checks,'issues':[],'metrics':metrics,
            'practice_summary':{},'trace_rows':[],
            'scope':('Yus encoder-only transfer, banking head/instruction excluded; prior two arms reused, timings sequential. ' if focus=='yus' else '')+'Small exploratory screen. Codec direction calibration only; inverse-only refusal untested. Cache pressure uses research capacity8. No held-out or training.',
            'origin':'Reusable pipeline','source_label':str(directory.relative_to(repo))}

def satisfaction_training_run(directory,repo,report):
    """Public aggregate projection; no request, target or tensor records."""
    results=report['results'];metrics=[]
    for arm,label in [('baseline','Original'),('candidate','Trained Yus')]:
        r=results[arm]
        for partition,title in [('fitting','Fitting'),('calibration','Calibration'),('development','New operations')]:
            for key in ['supported','forced_correct','correct_accepted','supported_refused','known_none_refused','known_none_accepted']:
                metrics.append({'label':f'{label}, {title}: '+key.replace('_',' '),'value':r[partition]['counts'][key],'unit':'count'})
        metrics.append({'label':label+': checkpoint','value':r['checkpoint_bytes']/1e6,'unit':'MB'})
        metrics.append({'label':label+': peak serving process RAM','value':r['peak_process_rss_bytes']/1e6,'unit':'MB'})
        for n,c in r['cost'].items():
            metrics.extend([{'label':f'{label}, {n} tools: fresh first p95','value':c['fresh_first_ms']['p95'],'unit':'ms'},
                            {'label':f'{label}, {n} tools: repeated p95','value':c['warm']['summary_ms']['repeated']['p95'],'unit':'ms'}])
    training=report['training'];candidate=results['candidate'];c=candidate['development']['counts'];b=results['baseline']['development']['counts']
    metrics.extend([{'label':'Optimizer steps','value':training['steps'],'unit':'count'},
                    {'label':'Training duration','value':training['training_seconds'],'unit':'seconds'},
                    {'label':'Encoder parameters','value':training['parameters'],'unit':'count'}])
    checks={'optimizer128':training['steps']==128,'weights_changed':training['initial_tensor_sha256']!=training['final_tensor_sha256']and training['sample_max_abs_change']>0,
            'reload_equivalent':training['reload_max_abs_score_difference']<=1e-5,'development_quality_passed':all(candidate['quality_gates'].values()),
            'strict_useful_gain':report['relative_gates']['strict_useful_gain'],'fresh_first_use_passed':candidate['cost_gates']['fresh_first100ms']}
    return {'key':str(directory.relative_to(repo/'benchmarks/runs')),'name':'satisfaction-'+directory.name,'kind':'experiment',
            'status':'candidate_rejected'if report['status']=='candidate_rejected'else 'research_gates_passed',
            'started_at':None,'time_basis':'Wall duration recorded; UTC start not stored','duration_seconds':number(report['elapsed_seconds']),
            'reason':'One fixed satisfaction fine-tune; scoped source-controlled pilot, no automatic promotion.',
            'outcome':f"New operations: {c['correct_accepted']}/{c['supported']} useful accepted versus {b['correct_accepted']}/{b['supported']} original; {c['forced_correct']}/{c['supported']} correct forced choices; {c['known_none_accepted']} unsupported accepted.",
            'data_label':'64 fitting, 16 calibration, 16 development; provisional AI-reviewed source contracts','data_version':None,
            'config_version':short_hash(report['plan_sha256']),'code_version':None,'code_version_kind':'Exact frozen execution plan',
            'model':'Yus satisfaction fine-tune versus matched MiniLM','revision':None,'synthetic':False,'evaluation_scored':True,'protected_confirmation_opened':False,
            'stages':[{'name':s,'status':'passed','seconds':None,'started_at':None,'reason':''}for s in report['stages']],
            'checks':checks,'issues':[],'metrics':metrics,'practice_summary':{},'trace_rows':[],
            'scope':'Small owned-contract seed; no natural-user/general reliability claim. No probes or original held-out scored. Cache8 resource diagnostic; sequential timings; launch includes guards/imports.',
            'origin':'Reusable pipeline','source_label':str(directory.relative_to(repo))}

def standard_run(directory,repo):
    report=load(directory/'report.json')
    if directory.parent.name=='satisfaction-training-v1'and isinstance(report,dict)and set(report.get('results',{}))=={'baseline','candidate'}:
        return satisfaction_training_run(directory,repo,report)
    if directory.parent.name=='joint-pair-trained-v1' and isinstance(report,dict) and 'prior_two_arms' in report:
        prior=load(repo/'research/joint-pair-v1/execution/report.json')
        return joint_pair_run(directory,repo,{**report,'results':{**prior['results'],'yus':report}})
    if directory.parent.name=='joint-pair-v1' and isinstance(report,dict) and set(report.get('results',{}))=={'cosine','joint'}:
        return joint_pair_run(directory,repo,report)
    if report is not None and (not isinstance(report,dict) or not isinstance(report.get('stages'),list)):return None
    markers=list(directory.glob('*.started.json'))
    if not report and not markers:return None
    starts={p.name.removesuffix('.started.json'):(load(p) or {}).get('started_utc') for p in markers}
    timestamps=sorted(t for t in starts.values() if isinstance(t,str) and t.endswith(('+00:00','Z')))
    stages=[]
    if report:
        for item in report['stages']:
            name=str(item.get('stage','unknown'));failure=load(directory/f'{name}.failed.json') or {}
            worker=(load(directory/f'{name}.worker.json') or {}) if item.get('status')=='failed' else {}
            stages.append({'name':name,'status':item.get('status','unknown'),'seconds':number(item.get('seconds')),
                           'started_at':starts.get(name),'reason':safe(worker.get('error') or failure.get('message'))})
    else:
        for name,started in sorted(starts.items(),key=lambda x:x[1] or ''):
            failure=load(directory/f'{name}.failed.json')
            stages.append({'name':name,'status':'failed' if failure else ('passed' if (directory/f'{name}.json').exists() else 'awaiting_report'),
                           'seconds':number((failure or {}).get('seconds')),'started_at':started,'reason':safe((failure or {}).get('message'))})
    freeze=load(directory/'freeze.json') or {};config=load(directory/'config.json') or {}
    synthetic=directory.name.startswith('engineering-smoke') or (directory/'smoke.job.json').exists() and not (directory/'train.started.json').exists() and not config
    kind='engineering_smoke' if synthetic else 'experiment'
    issues=[]
    for item in (report or {}).get('issues',[]):
        code=safe(item.get('code','issue'));message=safe(item.get('message',''))
        existing=next((v for v in issues if v['code']==code),None)
        if existing:
            existing['count']+=1
            if len(existing['examples'])<4:existing['examples'].append(message)
        else:issues.append({'code':code,'message':message,'count':1,'examples':[message]})
    practice=load(directory/'smoke.worker.json') or {}
    batch=practice.get('artificial_batch_audit',{})
    practice_summary={'menu_sizes':batch.get('case_option_counts',[]),'includes_no_match':batch.get('includes_none_valid'),
                      'includes_multiple_correct':batch.get('includes_multiple_valid'),'reload_difference':number(practice.get('reload_max_abs_error'))}
    files=freeze.get('files',{})
    data_hash=next((short_hash(v) for k,v in files.items() if '/challenges/' in k),None)
    code_hash=files.get(str(repo/'src/yus/experiment_pipeline.py'))
    status=(report or {}).get('status','awaiting_report')
    if status not in FINAL:status='awaiting_report'
    checks={safe(k):bool(v) for k,v in (report or {}).get('checks',{}).items() if isinstance(v,bool)}
    result='Artificial mechanism checks only' if synthetic else ('Training did not start' if status=='blocked' else '')
    metrics=[]
    evaluation=(report or {}).get('evaluation',{}).get('candidate',{})
    calibration=(report or {}).get('calibration',{})
    cohort_metrics=evaluation.get('metrics') or calibration.get('development_metrics',{}).get('candidate',{})
    gates=evaluation.get('gates') or calibration.get('development_gates',{})
    if gates:checks={safe(k):v for k,v in gates.items() if isinstance(v,bool)}
    for key,value in cohort_metrics.items():
        if number(value) is not None:metrics.append({'label':key.replace('_',' ').capitalize(),'value':value,'unit':'count'})
    if (report or {}).get('experiment_kind')=='frozen_picker_reliability':
        result=safe(report.get('reason'))
        candidate=calibration.get('candidate',{})
        endpoint=candidate.get('selected') or candidate.get('best_safe_diagnostic')
        if endpoint:
            label='Calibration' if candidate.get('feasible') else 'Calibration diagnostic only'
            for key,value in endpoint.get('metrics',{}).items():
                if number(value) is not None:metrics.append({'label':label+': '+key.replace('_',' '),'value':value,'unit':'count'})
        code_hash=files.get(str(repo/'src/yus/reliability_probe.py'))
    if (report or {}).get('experiment_kind')=='training_target_audit':
        result=safe(report.get('reason'))
        for key,value in report.get('audit_summary',{}).items():
            if number(value) is not None:metrics.append({'label':'Audit: '+key.replace('_',' '),'value':value,'unit':'count'})
        code_hash=files.get(str(repo/'src/yus/requirement_pilot.py')) or files.get(str(repo/'src/yus/training_label_audit.py'))
    trace_rows=[]
    if (report or {}).get('experiment_kind')=='fresh256_source_collection':
        result=safe(report.get('reason'))
    if (report or {}).get('experiment_kind')=='satisfaction_data_qualification':
        result=safe(report.get('reason'))
        for key,value in report.get('qualification_counts',{}).items():
            if number(value) is not None:metrics.append({'label':key.replace('_',' ').capitalize(),'value':value,'unit':'count'})
        code_hash=files.get(str(repo/'scripts/data_workspace.py'))
    if (report or {}).get('experiment_kind')=='fresh256_phase1':
        result=safe(report.get('reason'))
        quality=report.get('development',{}).get('counts',{})
        labels={'supported':'Supported requests','known_none':'Unsupported requests','forced_correct':'Correct choice when forced to answer','correct_accepted':'Useful answers accepted','supported_refused':'Valid requests refused','wrong_supported_accepted':'Wrong answers accepted','known_none_refused':'Unsupported requests refused','known_none_accepted':'Unsupported requests accepted'}
        for key,label in labels.items():
            value=quality.get(key)
            if number(value) is not None:metrics.append({'label':'Development: '+label,'value':value,'unit':'count'})
        costs=report.get('cost_summary',{})
        if all(number(quality.get(k)) is not None for k in ['supported','known_none','forced_correct','correct_accepted','supported_refused','known_none_refused']):
            result=f"{'Rejected' if status=='candidate_rejected' else 'Phase-one result'}: {quality['forced_correct']}/{quality['supported']} correct forced choices; {quality['correct_accepted']}/{quality['supported']} useful answers. Valid requests refused: {quality['supported_refused']}/{quality['supported']}; unsupported requests refused: {quality['known_none_refused']}/{quality['known_none']}."
        for key,label in [('fresh_model_ready_first_request_ms','Fresh first request after model loading'),('fresh_launch_to_first_response_ms','Process launch to first response')]:
            value=costs.get(key,{}).get('p95')
            if number(value) is not None:metrics.append({'label':'Timing: '+label+' p95','value':value,'unit':'ms'})
        for key,label in [('first_empty_cache','Warm model, new menu'),('cached','Cached menu'),('one_changed','One changed action'),('all_changed','All changed actions')]:
            value=costs.get('timings_ms',{}).get(key,{}).get('p95')
            if number(value) is not None:metrics.append({'label':'Timing: '+label+' p95','value':value,'unit':'ms'})
        for key,label in [('checkpoint_plus_profile_bytes','Checkpoint plus profile'),('observed_peak_process_rss_bytes','Observed peak process memory')]:
            value=costs.get(key)
            if number(value) is not None:metrics.append({'label':label,'value':value/1e6,'unit':'MB'})
        dev_gates=report.get('development_gates',{})
        checks={'development_quality_passed':bool(dev_gates) and all(v is True for v in dev_gates.values()),'short_compatibility_passed':report.get('short_compatibility_passed') is True,'fresh_first_use_passed':costs.get('cost_gates',{}).get('fresh_first100ms') is True}
        code_hash=files.get(str(repo/'src/yus/fresh256_pilot.py'))
    if (report or {}).get('experiment_kind')=='long_tool_input_accounting':
        result=safe(report.get('reason'))
        for budget in ['48','128','256']:
            counts=report.get('input_budget_counts',{}).get(budget,{})
            for key,label in [('qualified_contracts','Reviewed definitions that fit'),('complete_menus','Complete menus')]:
                value=counts.get(key)
                if number(value) is not None:metrics.append({'label':f'{budget}-token limit: {label}','value':value,'unit':'count'})
        code_hash=files.get(str(repo/'research/long-tool-input-v1/audit_saved_budgets.py'))
    if (report or {}).get('experiment_kind')=='representation_comparison':
        result=safe(report.get('reason'))
        labels={'contracts':'Tool definitions checked','fields':'Fields checked','prose_qualified':'Reviewed sentences that fit','named_facts_qualified':'Reviewed named facts that fit','prose_full_menus':'Complete menus: sentences','named_facts_full_menus':'Complete menus: named facts'}
        for key,label in labels.items():
            value=report.get('comparison_counts',{}).get(key)
            if number(value) is not None:metrics.append({'label':label,'value':value,'unit':'count'})
        code_hash=files.get(str(repo/'src/yus/representation_comparison.py'))
    if (report or {}).get('experiment_kind')=='compact_input_sensitivity':
        result=safe(report.get('reason'))
        diagnostic=report.get('diagnostic',{})
        for key in ['reference_cases','supported_reference_cases']:
            value=diagnostic.get(key)
            if number(value) is not None:metrics.append({'label':'Trace: '+key.replace('_',' '),'value':value,'unit':'count'})
        entries=diagnostic.get('results',[])
        old=next((r for r in entries if isinstance(r,dict) and r.get('arm')=='old'),{})
        enriched=next((r for r in entries if isinstance(r,dict) and r.get('arm')=='enriched'),{})
        new_by={r.get('id'):r for r in enriched.get('traces',[]) if isinstance(r,dict)}
        for row in old.get('traces',[]):
            if not isinstance(row,dict) or row.get('id') not in new_by:continue
            new=new_by[row['id']]
            trace_rows.append({'id':safe(row['id']),'reference_kind':safe(row.get('reference_kind')),
                'old_choice':safe(row.get('forced_choice_id')),'enriched_choice':safe(new.get('forced_choice_id')),
                'old_reference_hit':row.get('strict_reference_choice_hit') if type(row.get('strict_reference_choice_hit')) is bool else None,
                'enriched_reference_hit':new.get('strict_reference_choice_hit') if type(new.get('strict_reference_choice_hit')) is bool else None})
        code_hash=files.get(str(repo/'src/yus/compact_input_diagnostic.py'))
    if evaluation:result='Research evaluation recorded; no automatic promotion'
    if status=='failed':
        failure=next((s['reason'] for s in stages if s['status']=='failed' and s['reason']),None)
        result=failure or safe((report or {}).get('reason'))
    return {'key':str(directory.relative_to(repo/'benchmarks/runs')),'name':directory.name,'kind':kind,'status':status,
            'started_at':timestamps[0] if timestamps else None,'time_basis':'Recorded UTC stage start' if timestamps else 'Execution time not recorded',
            'duration_seconds':number((report or {}).get('wall_seconds')),'reason':safe((report or {}).get('reason')),
            'outcome':result,'data_label':'Artificial examples' if synthetic else Path(config.get('dataset','Not recorded')).name,
            'data_version':data_hash,'config_version':hashlib.sha256(json.dumps(config,sort_keys=True).encode()).hexdigest()[:12] if config else None,'code_version':short_hash(code_hash),'code_version_kind':'Pipeline file SHA-256',
            'model':freeze.get('model','Not recorded'),'revision':freeze.get('revision'),
            'synthetic':bool(synthetic),'evaluation_scored':(report or {}).get('evaluation_scored'),
            'protected_confirmation_opened':(report or {}).get('protected_confirmation_opened'),
            'stages':stages,'checks':checks,'issues':issues,'metrics':metrics,'practice_summary':practice_summary,'trace_rows':trace_rows,
            'scope':safe((report or {}).get('scope') or (report or {}).get('limitations')),
            'origin':'Reusable pipeline','source_label':str(directory.relative_to(repo))}

def legacy_runs(repo):
    """Explicit adapters keep unlike historical tasks separately labeled."""
    root=repo/'benchmarks/runs';rows=[]
    nli=load(root/'tiny-nli-v1/calibration.json')
    runtime=load(root/'runtime-options-v1/summary.json')
    audit=load(repo/'research/applicability-v1/assessment.json')
    specs=[]
    if nli:
        record=load(root/'tiny-nli-v1/development-nli.json') or {}
        m=nli['metrics']['nli']
        specs.append(('tiny-nli-v1','Tiny entailment qualification','legacy_experiment','candidate_rejected' if not nli['candidate_eligible'] else 'research_gates_passed',
            f'Development: {m["supported_forced_choice_correct"]}/{m["supported"]} supported choices correct; {m["none_accepted"]}/{m["none"]} unsupported accepted.',m,nli['candidate_gates'],record,nli.get('freeze'),
            '40 AI-authored development cases; confirmation and regression not scored.'))
    if runtime:
        m=runtime['metrics']['minilm']
        specs.append(('runtime-options-v1','MiniLM runtime acceptance','legacy_experiment','research_gates_passed' if runtime['acceptance_pass'] else 'candidate_rejected',
            f'{m["supported_forced_choice_correct"]}/{m["supported"]} supported choices correct; {m["supported_correct_accepted"]}/{m["supported"]} correctly accepted.',m,runtime['gates'],runtime,runtime.get('freeze'),
            '100 inspected AI-authored acceptance cases; historical refusal policy.'))
    for key,name,kind,status,outcome,metric,gates,record,version,scope in specs:
        stages=[{'name':k.replace('_',' '),'status':'passed' if v else 'failed','seconds':None,'started_at':None,'reason':''} for k,v in gates.items()]
        metrics=[{'label':k.replace('_',' ').capitalize(),'value':v,'unit':'count'} for k,v in metric.items() if number(v) is not None]
        latency=record.get('warm_latency_ms',record.get('cached_latency_ms',{})).get('p95')
        if number(latency) is not None:metrics.append({'label':'Recorded handler p95','value':latency,'unit':'ms'})
        rows.append({'key':key,'name':name,'kind':kind,'status':status,'started_at':None,'time_basis':'Execution timestamp unavailable; imported historical evidence',
            'duration_seconds':None,'reason':'Joint quality/resource targets did not pass.' if status=='candidate_rejected' else '',
            'outcome':outcome,'data_label':scope,'data_version':None,'code_version':short_hash(version),'code_version_kind':'Original experiment freeze digest',
            'model':record.get('model',{}).get('model','MiniLM / tiny NLI') if isinstance(record.get('model'),dict) else 'Not recorded','revision':None,
            'synthetic':False,'evaluation_scored':None,'protected_confirmation_opened':False if key=='tiny-nli-v1' else None,
            'stages':stages,'checks':{},'issues':[],'metrics':metrics,'scope':scope,'origin':'Imported legacy experiment','source_label':f'benchmarks/runs/{key}'})
    if audit:
        t=audit['totals'];agree=t['eligible_matches'];eligible=t['eligible']
        rows.append({'key':'applicability-source-audit','name':'Action-label source qualification','kind':'data_audit','status':'blocked' if not all(audit['gates'].values()) else 'research_gates_passed',
            'started_at':None,'time_basis':'Execution timestamp unavailable; imported historical evidence','duration_seconds':None,
            'reason':'Native labels require full-valid-set conversion before training.','outcome':f'{agree}/{eligible} eligible labels agree; {t["attempts"]} source attempts.',
            'data_label':'SGD + When2Call source feasibility','data_version':short_hash(audit['binding']['source_sha256']),'code_version':None,'code_version_kind':'Not recorded','model':'No model run','revision':None,
            'synthetic':False,'evaluation_scored':False,'protected_confirmation_opened':False,'stages':[{'name':k.replace('_',' '),'status':'passed' if v else 'blocked','seconds':None,'started_at':None,'reason':''} for k,v in audit['gates'].items()],
            'checks':{},'issues':[],'metrics':[{'label':'Eligible label agreement','value':100*agree/eligible,'unit':'%'},{'label':'Source attempts','value':t['attempts'],'unit':'count'}],
            'scope':'Data conversion feasibility, not model accuracy. AI-reviewed labels remain provisional.','origin':'Imported source audit','source_label':'research/applicability-v1/assessment.json'})
    return rows

class History:
    def __init__(self,db=DEFAULT_DB,repo=REPO):
        self.repo=Path(repo).resolve();self.db=Path(db);self.db.parent.mkdir(parents=True,exist_ok=True);self.lock=threading.Lock();self.last_sync=0.;self.warnings=[]
        with self.connect() as conn:
            conn.executescript('''PRAGMA journal_mode=WAL;
            CREATE TABLE IF NOT EXISTS runs(id TEXT PRIMARY KEY,run_key TEXT UNIQUE NOT NULL,name TEXT NOT NULL,kind TEXT NOT NULL,status TEXT NOT NULL,started_at TEXT,duration_seconds REAL,reason TEXT,payload TEXT NOT NULL,fingerprint TEXT NOT NULL,indexed_at TEXT NOT NULL);
            CREATE TABLE IF NOT EXISTS stages(run_id TEXT NOT NULL,name TEXT NOT NULL,status TEXT NOT NULL,seconds REAL,started_at TEXT,reason TEXT,PRIMARY KEY(run_id,name),FOREIGN KEY(run_id) REFERENCES runs(id));
            CREATE TABLE IF NOT EXISTS events(id INTEGER PRIMARY KEY AUTOINCREMENT,run_id TEXT NOT NULL,recorded_at TEXT NOT NULL,label TEXT NOT NULL,old_status TEXT,new_status TEXT,FOREIGN KEY(run_id) REFERENCES runs(id));
            CREATE INDEX IF NOT EXISTS runs_status ON runs(status); CREATE INDEX IF NOT EXISTS events_run ON events(run_id,id);''')
    @contextmanager
    def connect(self):
        c=sqlite3.connect(self.db,timeout=10);c.row_factory=sqlite3.Row;c.execute('PRAGMA foreign_keys=ON')
        try:
            with c:yield c
        finally:c.close()
    def save(self,payload):
        key=payload['key'];rid=hashlib.sha256(key.encode()).hexdigest()[:20]
        encoded=json.dumps(payload,sort_keys=True,allow_nan=False);fingerprint=hashlib.sha256(encoded.encode()).hexdigest();stamp=now()
        with self.connect() as conn:
            previous=conn.execute('SELECT fingerprint,status FROM runs WHERE id=?',(rid,)).fetchone()
            if previous and previous['fingerprint']==fingerprint:return False
            if previous and previous['status'] in FINAL and payload['status']=='awaiting_report':return False
            conn.execute('''INSERT INTO runs VALUES(?,?,?,?,?,?,?,?,?,?,?) ON CONFLICT(id) DO UPDATE SET name=excluded.name,kind=excluded.kind,status=excluded.status,started_at=excluded.started_at,duration_seconds=excluded.duration_seconds,reason=excluded.reason,payload=excluded.payload,fingerprint=excluded.fingerprint,indexed_at=excluded.indexed_at''',
                         (rid,key,payload['name'],payload['kind'],payload['status'],payload.get('started_at'),payload.get('duration_seconds'),payload.get('reason'),encoded,fingerprint,stamp))
            conn.execute('INSERT INTO events(run_id,recorded_at,label,old_status,new_status) VALUES(?,?,?,?,?)',
                         (rid,stamp,'Indexed saved run' if not previous else 'Observed run update',previous['status'] if previous else None,payload['status']))
            for stage in payload['stages']:
                conn.execute('''INSERT INTO stages VALUES(?,?,?,?,?,?) ON CONFLICT(run_id,name) DO UPDATE SET status=excluded.status,seconds=excluded.seconds,started_at=excluded.started_at,reason=excluded.reason''',
                             (rid,stage['name'],stage['status'],stage.get('seconds'),stage.get('started_at'),stage.get('reason')))
        return True
    def sync(self,force=False):
        with self.lock:
            if not force and time.monotonic()-self.last_sync<2:return
            warnings=[];root=self.repo/'benchmarks/runs';dirs={p.parent for p in root.rglob('report.json')}|{p.parent for p in root.rglob('*.started.json')}
            for directory in sorted(dirs):
                if root not in directory.resolve().parents:continue
                try:
                    payload=standard_run(directory,self.repo)
                    if payload:self.save(payload)
                except (ValueError,TypeError,OSError,KeyError,AttributeError,sqlite3.Error):warnings.append(f'Could not read a changing or invalid summary: {directory.name}')
            try:
                for payload in legacy_runs(self.repo):self.save(payload)
            except (ValueError,TypeError,OSError,KeyError,AttributeError,ZeroDivisionError,sqlite3.Error):warnings.append('A legacy summary could not be imported; existing history is retained.')
            self.warnings=warnings;self.last_sync=time.monotonic()
    def list(self,q='',status='',kind='',limit=50,offset=0):
        clauses=[];params=[]
        if q:clauses.append("instr(lower(name || ' ' || run_key || ' ' || coalesce(reason,'')),?)>0");params.append(q.lower()[:200])
        for name,value in (('status',status),('kind',kind)):
            if value:clauses.append(name+'=?');params.append(value[:80])
        where=' WHERE '+' AND '.join(clauses) if clauses else ''
        with self.connect() as conn:
            total=conn.execute('SELECT count(*) FROM runs'+where,params).fetchone()[0]
            rows=conn.execute('SELECT * FROM runs'+where+' ORDER BY started_at IS NULL,started_at DESC,run_key DESC LIMIT ? OFFSET ?',params+[max(1,min(200,limit)),max(0,offset)]).fetchall()
            counts={r['status']:r['n'] for r in conn.execute('SELECT status,count(*) n FROM runs GROUP BY status')}
            result=[]
            for row in rows:
                value=json.loads(row['payload']);value['id']=row['id'];value['indexed_at']=row['indexed_at'];value.pop('checks',None);value.pop('issues',None);value.pop('metrics',None);result.append(value)
        return {'runs':result,'total':total,'summary':{'total':sum(counts.values()),'by_status':counts},'updated_at':now(),'warnings':self.warnings}
    def detail(self,rid):
        with self.connect() as conn:
            row=conn.execute('SELECT * FROM runs WHERE id=?',(rid,)).fetchone()
            if not row:return None
            payload=json.loads(row['payload']);payload.update(id=rid,indexed_at=row['indexed_at'])
            payload['events']=[dict(r) for r in conn.execute('SELECT recorded_at,label,old_status,new_status FROM events WHERE run_id=? ORDER BY id DESC',(rid,))]
        return payload
