"""Frozen, provisional diagnostic evaluation; never used to tune the saved model."""
from __future__ import annotations

import argparse
import concurrent.futures
import importlib.metadata
import json
import platform
import resource
import subprocess
import sys
import time
from collections import defaultdict
from pathlib import Path

from .benchmark import digest, percentile, write_new
from .train_linear import probabilities


def load(artifact, device):
    from sentence_transformers import SentenceTransformer
    return SentenceTransformer(artifact['encoder'], revision=artifact['revision'], device=device,
                               trust_remote_code=False).float().eval()


def synchronize(device):
    import torch
    if device == 'mps':
        torch.mps.synchronize()
    elif device == 'cuda':
        torch.cuda.synchronize()


def memory(device):
    result = {'process_high_water_rss_bytes':resource.getrusage(resource.RUSAGE_SELF).ru_maxrss * (1 if sys.platform == 'darwin' else 1024),
              'note':'Process RSS high-water mark; accelerator snapshots are separate, not additive or peak GPU measurements.'}
    if device == 'mps':
        import torch
        result['mps_current_allocated_bytes'] = torch.mps.current_allocated_memory()
        result['mps_driver_allocated_bytes'] = torch.mps.driver_allocated_memory()
    return result


def predict(model, artifact, case, device):
    synchronize(device)
    start = time.perf_counter()
    try:
        v = model.encode([artifact['query_instruction']+'\n'+case['text']], normalize_embeddings=True)
        p = probabilities(v, artifact)[0]
        synchronize(device)
        choice = artifact['classes'][int(p.argmax())]
        result = {'id':case['id'], 'choice':choice, 'probabilities':dict(zip(artifact['classes'], map(float, p)))}
    except Exception as exc:
        result = {'id':case['id'], 'error':type(exc).__name__+': '+str(exc)[:300]}
    result['handler_ms'] = (time.perf_counter()-start)*1000
    return result


def evaluate(cases, predictions, thresholds=(.5,.8,.9,.95)):
    import math
    expected = {c['id']:c for c in cases}
    if len(expected) != len(cases) or len(predictions) != len(cases):
        raise ValueError('Incomplete or duplicate challenge coverage')
    by_id = {}
    for p in predictions:
        if p['id'] in by_id or p['id'] not in expected:
            raise ValueError('Duplicate or unknown prediction')
        if not p.get('error'):
            probs = p['probabilities']
            if not probs or any(not math.isfinite(v) or v < 0 or v > 1 for v in probs.values()) or not math.isclose(sum(probs.values()),1,abs_tol=1e-5):
                raise ValueError('Invalid probabilities')
            if p['choice'] not in probs or probs[p['choice']] != max(probs.values()):
                raise ValueError('Choice/probability mismatch')
        by_id[p['id']] = p
    slices = defaultdict(list)
    for c in cases:
        slices[c['slice']].append(c)
    metrics = {}
    def hit(c):return not by_id[c['id']].get('error') and by_id[c['id']].get('choice') == c['gold']
    def conf(c):return max(by_id[c['id']].get('probabilities',{}).values(),default=0.)
    for name, group in slices.items():
        ood = name.startswith('ood_')
        row = {'n':len(group), 'errors':sum(bool(by_id[c['id']].get('error')) for c in group)}
        if ood:
            row.update(forced_bank_labels=sum(by_id[c['id']].get('choice') is not None for c in group),
                       semantic_rejections=0, confidence_ge_90=sum(conf(c)>=.9 for c in group),
                       confidence_ge_95=sum(conf(c)>=.95 for c in group))
        else:
            row.update(correct=sum(hit(c) for c in group), accuracy=sum(hit(c) for c in group)/len(group),
                       wrong_confidence_ge_90=sum(not hit(c) and conf(c)>=.9 for c in group))
        metrics[name] = row
    pairs = defaultdict(list)
    for c in slices.get('contrastive',[]):pairs[c['group']].append(c)
    pair_correct = sum(len(v)==2 and all(hit(c) for c in v) for v in pairs.values())
    core = {c['group']:c for c in slices.get('clean',[])}
    typo = slices.get('typo',[])
    agreement = sum(by_id[c['id']].get('choice')==by_id[core[c['group']]['id']].get('choice') and not by_id[c['id']].get('error') for c in typo)
    short = [c for c in cases if c['slice']!='long_context']
    gates = []
    for threshold in thresholds:
        accepted = [c for c in short if not by_id[c['id']].get('error') and conf(c)>=threshold]
        wrong = sum(c['gold'] is None or not hit(c) for c in accepted)
        gates.append({'threshold':threshold,'accepted':len(accepted),'total':len(short),'coverage':len(accepted)/len(short),
                      'wrong_accepted':wrong,'accepted_error_rate':wrong/len(accepted) if accepted else None,
                      'ood_accepted':sum(c['gold'] is None for c in accepted)})
    supported = [c for c in short if c['gold'] is not None]
    calibration = []
    for i in range(10):
        bucket = [c for c in supported if not by_id[c['id']].get('error') and min(int(conf(c)*10),9)==i]
        if bucket:
            calibration.append(len(bucket)/len(supported)*abs(sum(conf(c) for c in bucket)/len(bucket)-sum(hit(c) for c in bucket)/len(bucket)))
    return {'slices':dict(metrics),'contrast_pairs':{'n':len(pairs),'both_correct':pair_correct},
            'typo_agreement':{'n':len(typo),'same_choice':agreement},'hypothetical_thresholds':gates,
            'threshold_note':'Diagnostic postprocessing on this authored mix, not an implemented rejection policy or population risk guarantee.',
            'supported_short_ece_10bin':sum(calibration),
            'human_reviewed':False}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--dataset',default='benchmarks/challenges/reliability-v1.json')
    parser.add_argument('--freeze',default='benchmarks/challenges/reliability-v1-freeze.json')
    parser.add_argument('--model',default='benchmarks/models/banking77-linear-v1.json')
    parser.add_argument('--device',choices=['cpu','mps','cuda'],default='cpu')
    parser.add_argument('--output')
    parser.add_argument('--cold-worker',action='store_true')
    a = parser.parse_args()
    data = json.loads(Path(a.dataset).read_text()); artifact=json.loads(Path(a.model).read_text())
    freeze=json.loads(Path(a.freeze).read_text())
    if digest(data)!=freeze['dataset_sha256'] or digest(artifact)!=freeze['model_sha256'] or artifact['classes']!=data['classes']:
        raise ValueError('Frozen dataset/model identity mismatch')
    if a.cold_worker:
        t0=time.perf_counter(); model=load(artifact,a.device)
        result=predict(model,artifact,data['cases'][0],a.device)
        print(json.dumps({'load_plus_first_request_seconds':time.perf_counter()-t0,'first_choice':result.get('choice'),'memory':memory(a.device)}))
        return
    if not a.output or Path(a.output).exists():raise ValueError('Supply a new output path')
    cold=[]
    for _ in range(3):
        t0=time.perf_counter()
        cmd=[sys.executable,'-m','yus.challenge','--dataset',a.dataset,'--freeze',a.freeze,'--model',a.model,'--device',a.device,'--cold-worker']
        child=subprocess.run(cmd,capture_output=True,text=True,timeout=120,check=True)
        measurement=json.loads(child.stdout.strip().splitlines()[-1]);measurement['fresh_process_wall_seconds']=time.perf_counter()-t0;cold.append(measurement)
    model=load(artifact,a.device)
    predict(model,artifact,data['cases'][0],a.device)
    truncation=[]; predictions=[]
    for c in data['cases']:
        tokens=len(model.tokenizer(artifact['query_instruction']+'\n'+c['text'])['input_ids'])
        if tokens>model.max_seq_length:truncation.append({'id':c['id'],'tokens':tokens,'limit':model.max_seq_length,'evidence_position':c.get('evidence_position')})
        predictions.append(predict(model,artifact,c,a.device))
    base={p['id']:p.get('choice') for p in predictions};burst=[c for c in data['cases'] if c['slice']=='clean'][:72]
    concurrency=[]
    for workers in [1,2,4]:
        completed=[]; started=time.perf_counter()
        with concurrent.futures.ThreadPoolExecutor(max_workers=workers) as pool:
            futures={}
            for c in burst:
                submitted=time.perf_counter(); f=pool.submit(predict,model,artifact,c,a.device);futures[f]=(c,submitted)
            for f in concurrent.futures.as_completed(futures):
                c,submitted=futures[f];r=f.result();completed.append({'id':c['id'],'queue_inclusive_ms':(time.perf_counter()-submitted)*1000,'choice':r.get('choice'),'error':r.get('error')})
        duration=time.perf_counter()-started
        concurrency.append({'workers':workers,'requests':len(burst),'seconds':duration,'requests_per_second':len(burst)/duration,
                            'queue_inclusive_median_ms':percentile([r['queue_inclusive_ms'] for r in completed],.5),
                            'queue_inclusive_p95_ms':percentile([r['queue_inclusive_ms'] for r in completed],.95),
                            'errors':sum(bool(r['error']) for r in completed),'choice_changes':sum(r['choice']!=base[r['id']] for r in completed)})
    result={'dataset_sha256':digest(data),'model_sha256':digest(artifact),'label_provenance':data['label_provenance'],
            'freeze_commit':'efb87ad','model_unchanged':digest(json.loads(Path(a.model).read_text()))==freeze['model_sha256'],
            'metrics':evaluate(data['cases'],predictions),'predictions':predictions,'truncation':truncation,
            'warm_latency':{'n':len(predictions),'median_ms':percentile([p['handler_ms'] for p in predictions],.5),'p95_ms':percentile([p['handler_ms'] for p in predictions],.95)},
            'fresh_process_starts':cold,'cold_note':'Fresh interpreter/model process, existing local checkpoint and OS disk caches; not a cold machine/network download.',
            'concurrency':concurrency,'concurrency_note':'72-request burst, shared model, one local process; queue-inclusive latency, not production load testing.',
            'memory':memory(a.device),'platform':platform.platform(),'device':a.device,
            'packages':{n:importlib.metadata.version(n) for n in ['torch','transformers','sentence-transformers','numpy']},
            'competitors':{'jev':'Not run: no configured connection/key found.','laya':'Separate local comparison, if available; not inferred from literature.'}}
    write_new(a.output,result)
    print(json.dumps({k:v for k,v in result.items() if k not in ['predictions','packages']},indent=2))


if __name__=='__main__':main()
