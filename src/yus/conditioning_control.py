"""One preregistered scalar-initialization control. No production worker edits."""
import argparse
import hashlib
import json
from pathlib import Path
import random
import subprocess
import sys
from types import SimpleNamespace

from . import experiment_worker as worker
from .experiment_pipeline import check_freeze,metrics,threshold,gates,comparison_gates
from .corpus_v2 import digest,encode

ROOT=Path(__file__).resolve().parents[2]
EVIDENCE=ROOT/'research/applicability-v2-investigation'
ORIGINAL=ROOT/'benchmarks/runs/pipeline-v2/applicability-bce-01'


def run(output):
    import torch
    output=Path(output).resolve();output.mkdir(parents=True,exist_ok=False)
    fit=json.loads((EVIDENCE/'headfit.json').read_text());plan=json.loads((EVIDENCE/'conditioning-control-plan.json').read_text())
    if not fit['passed_preregistered_checks']:raise ValueError('Training-only head fit did not qualify')
    check_freeze(SimpleNamespace(path=ORIGINAL))
    job=json.loads((ORIGINAL/'train.job.json').read_text());job['artifact_dir']=str(output/'train-artifacts')
    (output/'train.job.json').write_bytes(encode(job));trace=[];rng_digests={}
    Base=worker.Encoder
    class ConditionedEncoder(Base):
        def __init__(self,device,candidate=None):
            super().__init__(device,candidate)
            if candidate is None:
                with torch.no_grad():self.raw_scale.fill_(fit['fitted_raw_scale']);self.bias.fill_(fit['fitted_bias'])
                rng_digests['cpu_post_init']=digest(bytes(torch.get_rng_state().tolist()))
                if device=='mps':rng_digests['mps_post_init']=digest(bytes(torch.mps.get_rng_state().tolist()))
        def train_batch(self,cases):
            trace.append([c['id'] for c in cases]);return super().train_batch(cases)
    worker.Encoder=ConditionedEncoder
    report={'status':'failed','scope':'Preregistered conditioning-only diagnostic; no adoption or final evaluation'}
    try:worker.run(job,report)
    finally:worker.Encoder=Base
    expected=[];rng=random.Random(job['seed'])
    for _ in range(job['steps']):expected.append([c['id'] for c in rng.sample(job['cases'],min(job['batch_cases'],len(job['cases'])))])
    (output/'batch-trace.json').write_bytes(encode(trace));(output/'train.worker.json').write_bytes(encode(report))
    if trace!=expected:raise ValueError('Case sequence differs from fixed seed recipe; preserve without retry')
    check_freeze(SimpleNamespace(path=ORIGINAL))
    records={}
    for split in ['calibration','development']:
        score_job=json.loads((ORIGINAL/f'{split}-baseline.job.json').read_text())
        score_job.update(candidate_artifact=str(output/'train-artifacts'),artifact_dir=str(output/(split+'-artifacts')))
        jobpath=output/(split+'.job.json');jobpath.write_bytes(encode(score_job));recordpath=output/(split+'.worker.json')
        with (output/(split+'.log')).open('x') as log:
            result=subprocess.run([sys.executable,'-m','yus.experiment_worker','--job',str(jobpath),'--output',str(recordpath)],stdout=log,stderr=subprocess.STDOUT,timeout=180)
        if result.returncode:raise ValueError('Control scoring failed; preserve without retry')
        records[split]=json.loads(recordpath.read_text())
    cal_cases=json.loads((ORIGINAL/'calibration-baseline.job.json').read_text())['cases'];dev_cases=json.loads((ORIGINAL/'development-baseline.job.json').read_text())['cases']
    cut=threshold(cal_cases,records['calibration']['scores']);cal=metrics(cal_cases,records['calibration']['scores'],cut);dev=metrics(dev_cases,records['development']['scores'],cut)
    train=metrics(job['cases'],report['scores'],cut)
    original_report=json.loads((ORIGINAL/'calibration.json').read_text());baseline=original_report['development_metrics']['baseline']
    spec=json.loads((ORIGINAL/'config.json').read_text())['gates'];checks=gates(dev,records['development'],spec);checks.update(comparison_gates(dev,baseline))
    result={'type':'retrospective_mechanistic_control_not_confirmation','changed':'Only scalar initialization from train-only frozen-feature fit',
            'plan_sha256':digest((EVIDENCE/'conditioning-control-plan.json').read_bytes()),'headfit_sha256':digest((EVIDENCE/'headfit.json').read_bytes()),
            'original_train_job_sha256':digest((ORIGINAL/'train.job.json').read_bytes()),'control_code_sha256':digest(Path(__file__).read_bytes()),
            'batch_trace_sha256':digest(encode(trace)),'batch_sequence_matches_fixed_seed':trace==expected,'rng_digests':rng_digests,
            'cut':cut,'train':train,'calibration':cal,'development':dev,'development_gates':checks,
            'initial_head':{'scale':fit['fitted_scale'],'bias':fit['fitted_bias']},'final_head':{'scale':report['learned_scale'],'bias':report['learned_bias']},
            'total_parameters':report['total_parameters'],'serialized_weights_bytes':report['serialized_weights_bytes'],
            'protected_confirmation_opened':False,'research_evaluation_scored':False,'promoted':False,
            'interpretation':'Single-run diagnostic; cannot isolate intercept versus scale or certify out-of-distribution accuracy. Historical dropout masks were not logged.'}
    (output/'conditioning.json').write_bytes(encode(result));print(json.dumps(result,indent=2),flush=True)
    check_freeze(SimpleNamespace(path=ORIGINAL));return result

if __name__=='__main__':
    parser=argparse.ArgumentParser();parser.add_argument('--output',required=True);args=parser.parse_args();run(args.output)
