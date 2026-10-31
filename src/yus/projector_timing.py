"""Matched warmed serving measurements; projector never loaded by handler."""
import argparse
import gc
import json
import random
import resource
import statistics
import subprocess
import sys
import time
from pathlib import Path
from .projector_data import ROOT,read,sha,partition
from .projector_experiment import choices,model,SPEC
from . import adequacy as a
from .adequacy_evaluate import unit,logits
from .benchmark import digest,write_new,percentile
from .familiarity import familiarity


def state(j):
    import numpy as np
    cr=next(r for r in read(ROOT/'calibration-sealed.json')['records'] if r['job_id']==j['id']);p=ROOT/'calibration'/(j['id']+'.npz')
    if cr['job_sha256']!=digest(j) or cr['features_sha256']!=sha(p):raise ValueError('Calibration state differs')
    m=model(j)
    with np.load(p,allow_pickle=False) as v:ref=unit(v['fit'].copy())
    return m,ref,cr['threshold']

def handler(m,ref,threshold,j,r):
    x=a.raw_forward(m,a.Cache(m,'projector',[r]).batch([0],'mps')).cpu().numpy();z=logits(x,j['probe']);score=float(familiarity(unit(x),ref)[0])
    return int(z.argmax(1)[0]),score>=threshold

def child(payload):
    import torch
    from threadpoolctl import threadpool_limits
    j=read(payload)['job'];start=time.perf_counter();m,ref,t=state(j)
    with torch.inference_mode(),threadpool_limits(limits=1):handler(m,ref,t,j,partition('calibration')[0]);a.synchronize('mps')
    print('YUS_MEMORY_JSON='+json.dumps({'job_id':j['id'],'parameters':sum(p.numel() for p in m.parameters())+len(j['probe']['classes'])*385,'reference_bytes':ref.nbytes,
        'load_first_seconds':time.perf_counter()-start,'rss_high_water_bytes':resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,
        'mps_tensor_snapshot_bytes':torch.mps.current_allocated_memory(),'mps_driver_snapshot_bytes':torch.mps.driver_allocated_memory()}),flush=True)

def main():
    import torch
    from threadpoolctl import threadpool_limits
    c=choices()
    if not (ROOT/'final-complete.json').exists():raise ValueError('Final not complete')
    out=ROOT/'timing';out.mkdir();rows=sorted(partition('calibration'),key=lambda r:digest('projector-v1-timing|'+r['id']))[:128];sessions=[];mem=[]
    schema=read(ROOT/'initialization.json')['schema'];schemas=True
    for seed in SPEC['seeds']:
        jobs=[next(j for j in c['jobs'] if j['arm']==arm and j['seed']==seed) for arm in SPEC['primary']]
        for session in range(3):
            rng=random.Random(seed+1009*session);order=list(jobs);rng.shuffle(order);requests=list(rows);rng.shuffle(requests)
            for j in order:
                m,ref,t=state(j);schemas=schemas and {k:list(v.shape) for k,v in m.state_dict().items()}==schema
                with torch.inference_mode(),threadpool_limits(limits=1):
                    for r in requests[:10]:handler(m,ref,t,j,r)
                    elapsed=[]
                    for r in requests:
                        a.synchronize('mps');start=time.perf_counter();handler(m,ref,t,j,r);a.synchronize('mps');elapsed.append({'id':r['id'],'ms':(time.perf_counter()-start)*1000})
                record={'job_id':j['id'],'arm':j['arm'],'seed':seed,'session':session,'order':[v['id'] for v in order],'requests':elapsed,'median_ms':percentile([v['ms'] for v in elapsed],.5),'p95_ms':percentile([v['ms'] for v in elapsed],.95)}
                write_new(out/(j['id']+'-'+str(session)+'.json'),record);sessions.append(record)
                del m,ref;gc.collect();torch.mps.empty_cache()
        for j in jobs:
            p=out/(j['id']+'-child.json');write_new(p,{'job':j});process=subprocess.run([sys.executable,'-m','yus.projector_timing','--child',str(p)],capture_output=True,text=True,check=True)
            mem.append(json.loads(next(s for s in process.stdout.splitlines() if s.startswith('YUS_MEMORY_JSON=')).split('=',1)[1]))
    medians={arm:statistics.mean(r['median_ms'] for r in sessions if r['arm']==arm) for arm in SPEC['primary']}
    expected=22713216+20*385
    write_new(ROOT/'timing-complete.json',{'choices_sha256':digest(c),'sessions':sessions,'memory':mem,'mean_session_median_ms':medians,
       'ratio':medians[SPEC['primary'][1]]/medians[SPEC['primary'][0]],'same_export_schema_and_params':schemas and all(m['parameters']==expected for m in mem),
       'notes':['18sessions128requests10warmups; no concurrent model/CPUworkloads.','RSS highwater and overlapping MPS snapshots separate, not additive or peakGPUmemory.','Cachedload startup is not coldnetwork or reboot.']})

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--child');args=p.parse_args();child(args.child) if args.child else main()
