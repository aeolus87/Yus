"""Score an unchanged stopped-control checkpoint after a bound guard amendment."""
import argparse
import json
from pathlib import Path
import subprocess
import sys
from types import SimpleNamespace

from .experiment_pipeline import check_freeze,threshold,metrics,gates,comparison_gates
from .corpus_v2 import digest,encode

ROOT=Path(__file__).resolve().parents[2]
ORIGINAL=ROOT/'benchmarks/runs/pipeline-v2/applicability-bce-01'
EVIDENCE=ROOT/'research/applicability-v2-investigation'


def run(output):
    out=Path(output).resolve();amendment=json.loads((EVIDENCE/'conditioning-guard-amendment.json').read_text());verification=json.loads((EVIDENCE/'headfit-verification.json').read_text())
    reference=json.loads((out/'reference-batch-verification.json').read_text())
    if not reference['matches'] or reference['matching_steps']!=200:raise ValueError('Initialization-aware reference does not match')
    for name,expected in amendment['checkpoint_files_sha256'].items():
        if digest((out/name).read_bytes())!=expected:raise ValueError('Stopped checkpoint changed')
    actual=json.loads((out/'batch-trace.json').read_text());expected=json.loads((out/'reference-batch-trace.json').read_text())
    if actual!=expected:raise ValueError('Saved batch sequence differs')
    if digest((EVIDENCE/'headfit-verification.json').read_bytes())!=amendment['verifier_sha256']:raise ValueError('Verifier record changed')
    check_freeze(SimpleNamespace(path=ORIGINAL));records={}
    for split in ['calibration','development']:
        job=json.loads((ORIGINAL/f'{split}-baseline.job.json').read_text());assert job['mode']=='score'
        job.update(candidate_artifact=str(out/'train-artifacts'),artifact_dir=str(out/(split+'-artifacts')))
        jobpath=out/(split+'.job.json');jobpath.write_bytes(encode(job));recordpath=out/(split+'.worker.json')
        with (out/(split+'.log')).open('x') as log:
            process=subprocess.run([sys.executable,'-m','yus.experiment_worker','--job',str(jobpath),'--output',str(recordpath)],stdout=log,stderr=subprocess.STDOUT,timeout=180)
        if process.returncode:raise ValueError('Saved-control scoring failed; no retry')
        records[split]=json.loads(recordpath.read_text())
    cases={s:json.loads((ORIGINAL/f'{s}-baseline.job.json').read_text())['cases'] for s in records}
    train_job=json.loads((out/'train.job.json').read_text());train_record=json.loads((out/'train.worker.json').read_text())
    cut=threshold(cases['calibration'],records['calibration']['scores']);m={s:metrics(cases[s],records[s]['scores'],cut) for s in records}
    m['train']=metrics(train_job['cases'],train_record['scores'],cut)
    baseline=json.loads((ORIGINAL/'calibration.json').read_text())['development_metrics']['baseline'];spec=json.loads((ORIGINAL/'config.json').read_text())['gates']
    checks=gates(m['development'],records['development'],spec);checks.update(comparison_gates(m['development'],baseline))
    fit=json.loads((EVIDENCE/'headfit.json').read_text())
    result={'type':'retrospective_conditioning_diagnostic_not_confirmation','changed':'Only initial scalar parameters, fitted on training only',
            'original_guard_passed':False,'guard_validation_amended_without_retraining':True,'amendment_sha256':digest((EVIDENCE/'conditioning-guard-amendment.json').read_bytes()),
            'training_code_sha256':json.loads((out/'guard-failure.json').read_text())['control_code_sha256'],'score_recovery_code_sha256':digest(Path(__file__).read_bytes()),
            'initialization_aware_batch_reference_matches':actual==expected,'cut':cut,**m,'development_gates':checks,
            'initial_head':{'scale':fit['fitted_scale'],'bias':fit['fitted_bias']},'final_head':{'scale':train_record['learned_scale'],'bias':train_record['learned_bias']},
            'total_parameters':train_record['total_parameters'],'serialized_weights_bytes':train_record['serialized_weights_bytes'],
            'research_evaluation_scored':False,'protected_confirmation_opened':False,'promoted':False,
            'limits':'One retrospective intervention. Historical per-step batch/dropout states were not logged; initialization-aware reference is reconstructed. Scale versus intercept effects are not separated.'}
    (out/'conditioning.json').write_bytes(encode(result));check_freeze(SimpleNamespace(path=ORIGINAL));print(json.dumps(result,indent=2),flush=True);return result

if __name__=='__main__':
    parser=argparse.ArgumentParser();parser.add_argument('--output',required=True);args=parser.parse_args();run(args.output)
