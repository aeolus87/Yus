"""Frozen hybrid versus SupCon timing supplement; original CE panel unchanged."""
import argparse
import gc
import hashlib
import json
import platform
import random
import resource
import subprocess
import sys
import time
from pathlib import Path

from .adequacy import PROTOCOL,Cache,raw_forward,synchronize
from .adequacy_data import partition
from .adequacy_evaluate import ROOT,job_record,job_model,unit,logits
from .benchmark import digest,percentile,write_new
from .familiarity import familiarity


def inference_state(job,device):
    import numpy as np
    model=job_model(job,device)
    p=ROOT/'calibration'/job['id']/'features.npz'
    sealed=json.loads((ROOT/'calibration-sealed.json').read_text())
    record=next(r for r in sealed['records'] if r['job_id']==job['id'])
    if record['job_sha256']!=digest(job) or hashlib.sha256(p.read_bytes()).hexdigest()!=record['features_sha256']:
        raise ValueError('Timing calibration state changed')
    with np.load(p,allow_pickle=False) as a:reference=unit(a['fit'].copy())
    return model,reference


def handler(model,reference,job,row,device):
    features=Cache(model,job['task'],[row]).batch([0],device)
    raw=raw_forward(model,features).cpu().numpy()
    choice=int(logits(raw,job['probe']).argmax(axis=1)[0])
    score=float(familiarity(unit(raw),reference)[0])
    return choice,score


def child(payload,device):
    import torch
    from threadpoolctl import threadpool_limits
    record=json.loads(Path(payload).read_text());job=record['job']
    if digest(job)!=record['job_sha256']:raise ValueError('Child job changed')
    started=time.perf_counter();model,reference=inference_state(job,device)
    rows=partition(PROTOCOL['data_root'],job['task'],'calibration')
    with torch.inference_mode(),threadpool_limits(limits=1):
        handler(model,reference,job,rows[0],device);synchronize(device)
    result={'job_id':job['id'],'parameter_count':sum(p.numel() for p in model.parameters())+len(job['probe']['classes'])*385,
            'parameter_float32_bytes':(sum(p.numel() for p in model.parameters())+len(job['probe']['classes'])*385)*4,
            'reference_bytes':reference.nbytes,'load_and_first_handler_seconds':time.perf_counter()-started,
            'process_rss_high_water_bytes':resource.getrusage(resource.RUSAGE_SELF).ru_maxrss*(1 if sys.platform=='darwin' else 1024)}
    if device=='mps':
        result.update(mps_current_tensor_bytes=torch.mps.current_allocated_memory(),mps_driver_snapshot_bytes=torch.mps.driver_allocated_memory())
    print('YUS_MEMORY_JSON='+json.dumps(result),flush=True)


def main():
    import torch
    from threadpoolctl import threadpool_limits
    sealed=job_record()
    if not (ROOT/'final-complete.json').exists():raise ValueError('Final inference not complete')
    device=json.loads((ROOT/'choices-sealed.json').read_text())['device']
    out=ROOT/'hybrid-timing-v1';out.mkdir(exist_ok=False);measurements=[];memories=[]
    freeze=json.loads(Path('benchmarks/models/hybrid-timing-v1-freeze.json').read_text())
    if freeze['implementation_sha256']!=hashlib.sha256(Path(__file__).read_bytes()).hexdigest():raise ValueError('Timing supplement implementation changed')
    if freeze['evaluation_jobs_sha256']!=digest(sealed):raise ValueError('Timing jobs changed')
    if freeze['calibration_seal_sha256']!=digest(json.loads((ROOT/'calibration-sealed.json').read_text())):raise ValueError('Calibration seal changed')
    for task in PROTOCOL['tasks']:
        rows=partition(PROTOCOL['data_root'],task,'calibration')
        rows=sorted(rows,key=lambda r:digest('adequacy-timing|'+r['id']))[:128]
        for seed in PROTOCOL['seeds']:
            jobs=[next(j for j in sealed['jobs'] if j['task']==task and j['objective']==kind and j['seed']==seed and 'selected' in j['tags'])
                  for kind in ['supcon','hybrid']]
            for session in range(3):
                rng=random.Random(seed+1009*session);order=list(jobs);rng.shuffle(order)
                request_order=list(rows);rng.shuffle(request_order)
                for job in order:
                    model,reference=inference_state(job,device)
                    with torch.inference_mode(),threadpool_limits(limits=1):
                        for row in request_order[:10]:handler(model,reference,job,row,device)
                        elapsed=[]
                        for row in request_order:
                            synchronize(device);started=time.perf_counter()
                            handler(model,reference,job,row,device);synchronize(device)
                            elapsed.append({'id':row['id'],'ms':(time.perf_counter()-started)*1000})
                    record={'job_id':job['id'],'task':task,'objective':job['objective'],'seed':seed,'session':session,
                            'model_order':[j['id'] for j in order], 'n':len(elapsed),
                            'median_ms':percentile([e['ms'] for e in elapsed],.5),
                            'p95_ms':percentile([e['ms'] for e in elapsed],.95),'requests':elapsed}
                    measurements.append(record);write_new(out/f"{job['id']}-session-{session}.json",record)
                    del model,reference;gc.collect()
                    if device=='mps':torch.mps.empty_cache()
            for job in jobs:
                payload=out/(job['id']+'-child-job.json')
                write_new(payload,{'job':job,'job_sha256':digest(job)})
                started=time.perf_counter()
                process=subprocess.run([sys.executable,'-m','yus.hybrid_timing','--child-job',str(payload),'--device',device],
                        capture_output=True,text=True,check=True)
                line=next(v for v in process.stdout.splitlines() if v.startswith('YUS_MEMORY_JSON='))
                memory=json.loads(line.split('=',1)[1]);memory['spawn_load_first_seconds']=time.perf_counter()-started
                memories.append(memory)
    write_new(out/'complete.json',{'freeze_sha256':digest(freeze),'evaluation_jobs_sha256':digest(sealed),'measurements':measurements,'memory':memories,
        'notes':['Batch-one local MPS/CPU inference; no concurrent training or model workloads.',
            'Three randomized paired model/request-order sessions; median and p95 per session, 128 calibration requests, ten warmups.',
            'Child RSS is whole-process high-water; MPS tensor/driver snapshots overlap and must not be summed.',
            'Child uses cached files; startup is not a reboot or network download; MPS snapshot is not peak GPU memory.']})


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--child-job');p.add_argument('--device',default='mps');a=p.parse_args()
    child(a.child_job,a.device) if a.child_job else main()
