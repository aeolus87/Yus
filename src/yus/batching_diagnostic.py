"""Fresh-process serial/batched option-cache comparison, unchanged encoder."""
import argparse
import json
from pathlib import Path
import subprocess
import sys

from . import experiment_worker as worker
from .experiment_pipeline import metrics,quantile,check_freeze
from .corpus_v2 import digest,encode
from types import SimpleNamespace

class BatchedEncoder(worker.Encoder):
    def prepare(self,options):
        missing=[];seen=set()
        # Protect all currently needed hits before inserting new cache entries.
        for option in options:
            text=option['text'];self.validate(text,'action')
            if text in self.cache:self.cache.move_to_end(text)
            elif text not in seen:missing.append(text);seen.add(text)
        if missing:
            vectors=self.vectors(missing,'action').detach().float()
            for i,text in enumerate(missing):
                self.cache[text]=vectors[i:i+1]
                if len(self.cache)>256:self.cache.popitem(last=False)
        for option in options:self.cache.move_to_end(option['text'])


def child(job_path,output,batched):
    job=json.loads(Path(job_path).read_text());report={'status':'failed'};original=worker.Encoder
    if batched:worker.Encoder=BatchedEncoder
    try:worker.run(job,report)
    finally:worker.Encoder=original
    Path(output).write_bytes(encode(report))


def benchmark(output):
    root=Path(__file__).resolve().parents[2];run=root/'benchmarks/runs/pipeline-v2/applicability-bce-01';out=Path(output).resolve();out.mkdir(parents=True,exist_ok=False)
    check_freeze(SimpleNamespace(path=run));template=json.loads((run/'development-baseline.job.json').read_text());reference=json.loads((run/'development-baseline.worker.json').read_text());cut=json.loads((run/'calibration.json').read_text())['thresholds']['baseline'];expected=metrics(template['cases'],reference['scores'],cut);by={r['id']:r['scores'] for r in reference['scores']}
    entries=[]
    for index,mode in enumerate(['serial','batched','batched','serial']):
        job={**template,'artifact_dir':str(out/f'{index}-{mode}-artifacts')};path=out/f'{index}-{mode}.job.json';path.write_bytes(encode(job));record=out/f'{index}-{mode}.worker.json'
        command=[sys.executable,'-m','yus.batching_diagnostic','--child-job',str(path),'--child-output',str(record)]+(['--batched'] if mode=='batched' else [])
        with (out/f'{index}-{mode}.log').open('x') as log:process=subprocess.run(command,stdout=log,stderr=subprocess.STDOUT,timeout=180)
        if process.returncode:raise ValueError('Batching child failed; preserve without retry')
        r=json.loads(record.read_text());actual=metrics(job['cases'],r['scores'],cut)
        if {x['id'] for x in r['scores']}!=set(by):raise ValueError('Batching score coverage differs')
        error=max(abs(v-by[row['id']][k]) for row in r['scores'] for k,v in row['scores'].items())
        entry={'mode':mode,'order':index,'score_max_abs_error':error,'decisions_match':actual==expected,'metrics':actual,'total_parameters':r['total_parameters'],'rss_bytes':r['process_peak_rss_bytes'],'p95_ms':{name:quantile([v['seconds']*1000 for v in r[key]]) for name,key in [('first_pass','first_pass_handler_timings'),('cached','cached_handler_timings'),('changed_options','changed_options_handler_timings')]}}
        entries.append(entry);print(entry,flush=True)
        if error>1e-4 or actual!=expected:raise ValueError('Batching equivalence gate failed; no cutoff retuning')
    result={'scope':'Retrospective speed/equivalence prototype, not model adoption','plan_sha256':digest((root/'research/applicability-v2-investigation/batching-plan.json').read_bytes()),'code_sha256':digest(Path(__file__).read_bytes()),'fixed_cut':cut,'entries':entries,'all_equivalence_checks_pass':True,'weights_changed':False,'research_evaluation_scored':False,'protected_confirmation_opened':False}
    (out/'batching.json').write_bytes(encode(result));check_freeze(SimpleNamespace(path=run));return result

if __name__=='__main__':
    parser=argparse.ArgumentParser();parser.add_argument('--output');parser.add_argument('--child-job');parser.add_argument('--child-output');parser.add_argument('--batched',action='store_true');args=parser.parse_args()
    if args.child_job:child(args.child_job,args.child_output,args.batched)
    else:benchmark(args.output)
