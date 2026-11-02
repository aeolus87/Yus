"""Run only the independently reviewed local pure native fixture plan."""
from pathlib import Path
import hashlib,json,os,subprocess,tempfile,sys
ROOT=Path(__file__).resolve().parents[2];STUDY=Path(__file__).resolve().parent
sha=lambda p:hashlib.sha256(p.read_bytes()).hexdigest()
def read(p):return json.loads(p.read_text())
def main():
    approval=read(STUDY/'native-execution-review.json');plan=read(STUDY/'native-fixture-plan.json')
    if approval.get('status')!='approved_exact_native_fixtures_once' or approval.get('plan_sha256')!=sha(STUDY/'native-fixture-plan.json'):raise ValueError('Exact independent native review required')
    if approval.get('runner_sha256')!=sha(Path(__file__)):raise ValueError('Fixture runner changed')
    for p,h in approval['code_sha256'].items():
        if sha(ROOT/p)!=h:raise ValueError('Native code changed: '+p)
    out=STUDY/'native-execution';out.mkdir(exist_ok=False)
    rows={};jobs=[]
    with tempfile.TemporaryDirectory(prefix='yus-data-fixtures-')as temp:
        env=os.environ.copy();env.update({k:v.replace('<temporary_directory>',temp)for k,v in plan['env_constraints'].items()})
        for name in ['python','javascript','go','rust_compile','rust_run']:
            cmd=[arg.replace('<temporary_directory>',temp)for arg in plan['commands'][name]]
            try:
                p=subprocess.run(cmd,cwd=ROOT,env=env,capture_output=True,text=True,timeout=plan['each_command_timeout_seconds'])
            except (subprocess.TimeoutExpired,OSError)as exc:
                (out/'failure.json').write_text(json.dumps({'status':'failed_no_automatic_retry','job':name,'error':str(exc),'jobs':jobs},indent=2)+'\n')
                for field in ('stdout','stderr'):
                    value=getattr(exc,field,None)or ''
                    if isinstance(value,bytes):value=value.decode(errors='replace')
                    (out/(name+'.'+field)).write_text(value[:20000])
                raise
            (out/(name+'.stdout')).write_text(p.stdout);(out/(name+'.stderr')).write_text(p.stderr)
            jobs.append({'name':name,'returncode':p.returncode})
            if p.returncode:
                (out/'failure.json').write_text(json.dumps({'jobs':jobs,'status':'failed_no_automatic_retry'},indent=2)+'\n');raise RuntimeError(name+' native fixture failed')
            if name!='rust_compile':
                language='rust' if name=='rust_run' else name
                result=[json.loads(line)for line in p.stdout.splitlines()if line.strip()]
                if len(result)!=plan['fixtures'][language] or not all(r.get('matched')is True and r['actual']==r['expected']for r in result):raise ValueError('Native witness count/output mismatch')
                rows[language]=result
    result={'status':'all_24_native_operation_witnesses_passed','plan_sha256':sha(STUDY/'native-fixture-plan.json'),'review_sha256':sha(STUDY/'native-execution-review.json'),'jobs':jobs,'witnesses':rows,'no_model_or_training':True,'limits':'24 concrete input/output assertions, not execution proof of100 request labels or universal negative capabilities'}
    (out/'summary.json').write_text(json.dumps(result,indent=2)+'\n');print(json.dumps({'status':result['status'],'witnesses':sum(len(v)for v in rows.values())}))
if __name__=='__main__':main()
