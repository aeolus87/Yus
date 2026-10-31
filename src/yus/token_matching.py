"""Frozen FastFit-inspired token-similarity ablation; see the experiment brief."""
from __future__ import annotations

import argparse
import gc
import hashlib
import importlib.metadata
import json
import platform
import random
import time
from pathlib import Path

from .benchmark import digest, percentile, write_new
from .challenge import load, synchronize
from .compression import data
from .familiarity import familiarity
from .train_linear import probabilities

PROTOCOL={'seeds':[87,137,2026],'arms':['pooled','tokens'],'steps':400,
          'learning_rate':2e-5,'weight_decay':.01,'clip_norm':1.,'temperature':.1,
          'classes_per_batch':16,'examples_per_class':2,'scoring_token_cap':64,
          'encoder_token_cap':256,'head_C_grid':[.1,1,10,100], 'gate_quantiles':[.01,.05],
          'initialization':'same pinned pretrained six-layer reader; final fixed step only',
          'similarity':'pooled cosine vs mean query-token MaxSim; content only, same mask',
          'serving':['pooled_head','token_medoid'], 'references':'one fitting-example medoid per class',
          'order':{'87':['pooled','tokens'],'137':['tokens','pooled'],'2026':['pooled','tokens']},
          'targets':{'mean_dev_gain':.005,'max_per_seed_dev_loss':.005,
              'min_official_mean_gain':0.,'max_primary_latency_ratio':1.10,
              'correct_accepted_supported_short_must_not_decrease':True,
              'accepted_unsupported_must_not_increase':True},
          'status':'inspected diagnostics, no fresh final data or full FastFit reproduction'}


def maxsim(query,query_mask,reference,reference_mask):
    """Normalized contextual tokens in, directed mean-of-max cosine out."""
    import torch
    if query.ndim!=3 or reference.ndim!=3 or query.shape[2]!=reference.shape[2]:
        raise ValueError('Invalid token shapes')
    if query_mask.shape!=query.shape[:2] or reference_mask.shape!=reference.shape[:2]:
        raise ValueError('Invalid mask shapes')
    if not query_mask.any(dim=1).all() or not reference_mask.any(dim=1).all():
        raise ValueError('Every example needs a content token')
    chunks=[]
    for start in range(0,len(query),4):
        q=query[start:start+4]; mask=query_mask[start:start+4]
        scores=torch.einsum('bid,cjd->bcij',q,reference)
        scores=scores.masked_fill(~reference_mask[None,:,None,:],-1e4)
        best=scores.max(dim=-1).values
        chunks.append((best*mask[:,None,:]).sum(dim=-1)/mask.sum(dim=1)[:,None])
    return torch.cat(chunks,dim=0)


def score_loss(scores,labels,temperature=.1):
    import torch
    diagonal=torch.eye(len(labels),device=scores.device,dtype=torch.bool)
    positives=(labels[:,None]==labels[None,:])&~diagonal
    if scores.shape!=(len(labels),len(labels)) or not positives.any(dim=1).all():
        raise ValueError('Square similarities and same-label partners required')
    logits=(scores/temperature).masked_fill(diagonal,-1e9)
    logp=logits-torch.logsumexp(logits,dim=1,keepdim=True)
    return -((logp*positives).sum(dim=1)/positives.sum(dim=1)).mean()


def represent(model,instruction,rows,device):
    """Same encoder input and content positions for either training/scoring arm."""
    import torch
    prefix=instruction+'\n'
    tokenizer=model[0].tokenizer
    if not tokenizer.is_fast:raise ValueError('Offset-aware fast tokenizer required')
    batch=tokenizer([prefix+r['text'] for r in rows],padding=True,truncation=True,
                    max_length=PROTOCOL['encoder_token_cap'],return_tensors='pt',
                    return_offsets_mapping=True,return_special_tokens_mask=True)
    offsets=batch.pop('offset_mapping'); special=batch.pop('special_tokens_mask')
    positions=torch.zeros((len(rows),64),dtype=torch.long)
    mask=torch.zeros((len(rows),64),dtype=torch.bool)
    content_counts=[]
    for i in range(len(rows)):
        valid=((offsets[i,:,0]>=len(prefix))&(offsets[i,:,1]>offsets[i,:,0])&
               ~special[i].bool()&batch['attention_mask'][i].bool()).nonzero().flatten()
        content_counts.append(len(valid));valid=valid[:64]
        if not len(valid):raise ValueError('No readable content tokens')
        positions[i,:len(valid)]=valid;mask[i,:len(valid)]=True
    features={k:v.to(device) for k,v in batch.items()}
    output=model(features)['token_embeddings']
    positions=positions.to(device);mask=mask.to(device)
    tokens=output.gather(1,positions[:,:,None].expand(-1,-1,output.shape[-1]))
    pooled=torch.nn.functional.normalize((tokens*mask[:,:,None]).sum(dim=1)/mask.sum(dim=1)[:,None],dim=1)
    return pooled,tokens,mask,content_counts


def pooled_features(model,old,rows,device):
    import numpy as np
    import torch
    parts=[]
    with torch.inference_mode():
        for start in range(0,len(rows),64):
            pooled,_,_,_=represent(model,old['query_instruction'],rows[start:start+64],device)
            parts.append(pooled.cpu().numpy())
    return np.concatenate(parts)


def medoids(features,rows,classes):
    import numpy as np
    result=[]
    for c in classes:
        ix=[i for i,r in enumerate(rows) if r['category']==c]
        centroid=features[ix].mean(axis=0)
        result.append(ix[int(np.argmax(features[ix]@centroid))])
    return result


def evaluate(model,head,old,rows,refs,device):
    import numpy as np
    import torch
    pooled=[];token_scores=[];counts=[]
    with torch.inference_mode():
        for start in range(0,len(rows),64):
            p,t,m,n=represent(model,old['query_instruction'],rows[start:start+64],device)
            scores=maxsim(torch.nn.functional.normalize(t,dim=-1),m,*refs)
            pooled.append(p.cpu().numpy());token_scores.append(scores.cpu().numpy());counts+=n
    x=np.concatenate(pooled)
    return x,{'pooled_head':probabilities(x,head).argmax(axis=1),
              'token_medoid':np.concatenate(token_scores).argmax(axis=1)},counts


def metrics(rows,choice,scores,thresholds):
    predictions=[{'id':r['id'],'choice':p,'familiarity':float(s)} for r,p,s in zip(rows,choice,scores)]
    slices={};gates={}
    for name in sorted({r['slice'] for r in rows}):
        ix=[i for i,r in enumerate(rows) if r['slice']==name]
        slices[name]={'n':len(ix),'correct':sum(rows[i]['gold']==choice[i] for i in ix)}
        for q,threshold in thresholds.items():
            accepted=[i for i in ix if scores[i]>=threshold]
            gates.setdefault(q,{})[name]={'n':len(ix),'accepted':len(accepted),'rejected':len(ix)-len(accepted),
                'accepted_correct':sum(rows[i]['gold']==choice[i] for i in accepted)}
    return {'predictions':predictions,'slices':slices,'gates':gates}


def timing(model,head,old,fit_features,refs,clean,device):
    import torch
    from threadpoolctl import threadpool_limits
    result={}
    with torch.inference_mode(),threadpool_limits(limits=1):
        for scorer in PROTOCOL['serving']:
            def predict(row):
                p,t,m,_=represent(model,old['query_instruction'],[row],device)
                if scorer=='pooled_head':
                    probabilities(p.cpu().numpy(),head).argmax(axis=1)
                else:
                    maxsim(torch.nn.functional.normalize(t,dim=-1),m,*refs).argmax(dim=1).cpu()
                familiarity(p.cpu().numpy(),fit_features)
            for row in clean[:3]:predict(row)
            repeats=[]
            for repeat in range(3):
                elapsed=[]
                for row in clean:
                    synchronize(device);start=time.perf_counter();predict(row);synchronize(device)
                    elapsed.append((time.perf_counter()-start)*1000)
                repeats.append({'n':len(elapsed),'median_ms':percentile(elapsed,.5),'p95_ms':percentile(elapsed,.95)})
            result[scorer]=repeats
    return result


def main():
    import numpy as np
    import torch
    from sklearn.linear_model import LogisticRegression
    from threadpoolctl import threadpool_limits
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--device',choices=['mps','cpu','cuda'],default='mps')
    parser.add_argument('--output-dir',required=True)
    a=parser.parse_args();out=Path(a.output_dir);out.mkdir(parents=True,exist_ok=False)
    brief=Path('benchmarks/TOKEN_MATCHING_V1_BRIEF.md').read_bytes()
    write_new(out/'protocol.json',dict(PROTOCOL,brief_sha256=hashlib.sha256(brief).hexdigest()))
    old=json.loads(Path('benchmarks/models/banking77-linear-v1.json').read_text())
    fit,dev,held=data(old)
    challenge=json.loads(Path('benchmarks/challenges/reliability-v1.json').read_text());cases=challenge['cases']
    groups={c:[i for i,r in enumerate(fit) if r['category']==c] for c in old['classes']}
    all_results=[]
    for seed in PROTOCOL['seeds']:
        for arm in PROTOCOL['order'][str(seed)]:
            run=out/f'{arm}-{seed}';run.mkdir()
            model=load(old,a.device);torch.manual_seed(seed);np.random.seed(seed)
            rng=random.Random(seed);model.train()
            optimizer=torch.optim.AdamW(model.parameters(),lr=2e-5,weight_decay=.01)
            losses=[];start=time.perf_counter()
            for step in range(PROTOCOL['steps']):
                selected=rng.sample(old['classes'],16)
                ix=[i for c in selected for i in rng.sample(groups[c],2)]
                labels=torch.arange(16,device=a.device).repeat_interleave(2)
                optimizer.zero_grad(set_to_none=True)
                pooled,tokens,mask,_=represent(model,old['query_instruction'],[fit[i] for i in ix],a.device)
                if arm=='pooled':scores=pooled@pooled.T
                else:
                    normalized=torch.nn.functional.normalize(tokens,dim=-1)
                    scores=maxsim(normalized,mask,normalized,mask)
                loss=score_loss(scores,labels)
                if not torch.isfinite(loss):raise RuntimeError('Nonfinite loss')
                loss.backward();torch.nn.utils.clip_grad_norm_(model.parameters(),1.);optimizer.step()
                losses.append(float(loss.detach().cpu()))
                if (step+1)%50==0:print(json.dumps({'arm':arm,'seed':seed,'step':step+1,'loss':losses[-1]}),flush=True)
            synchronize(a.device);training_seconds=time.perf_counter()-start
            del optimizer;model.eval();gc.collect()
            model.save_pretrained(str(run/'encoder'),safe_serialization=True)
            manifest={str(p.relative_to(run/'encoder')):hashlib.sha256(p.read_bytes()).hexdigest()
                      for p in sorted((run/'encoder').rglob('*')) if p.is_file()}
            xf,xd=[pooled_features(model,old,r,a.device) for r in [fit,dev]]
            trials=[];best=None
            with threadpool_limits(limits=4):
                for c in PROTOCOL['head_C_grid']:
                    h=LogisticRegression(C=c,max_iter=1000).fit(xf,[r['category'] for r in fit])
                    acc=float(np.mean(h.predict(xd)==[r['category'] for r in dev]))
                    trials.append({'C':c,'dev_accuracy':acc})
                    if best is None or acc>best[0]:best=acc,c,h
            acc,c,h=best
            head={'classes':h.classes_.tolist(),'coefficients':h.coef_.tolist(),'intercept':h.intercept_.tolist(),
                  'temperature':1.,'selected_C':c,'query_instruction':old['query_instruction'],
                  'arm':arm,'seed':seed,'encoder_files_sha256':manifest,'protocol_sha256':digest(PROTOCOL)}
            write_new(run/'head.json',head)
            reference_ix=medoids(xf,fit,head['classes'])
            with torch.inference_mode():
                _,rt,rm,_=represent(model,old['query_instruction'],[fit[i] for i in reference_ix],a.device)
                refs=(torch.nn.functional.normalize(rt,dim=-1),rm)
            np.savez_compressed(run/'prototypes.npz',tokens=refs[0].cpu().numpy(),mask=rm.cpu().numpy())
            with threadpool_limits(limits=1):
                ds=familiarity(xd,xf)
                thresholds={str(q):float(np.quantile(ds,q,method='lower')) for q in PROTOCOL['gate_quantiles']}
            write_new(run/'gate-and-references.json',{'thresholds':thresholds,'fitting_row_indices':reference_ix,
                'prototypes_sha256':hashlib.sha256((run/'prototypes.npz').read_bytes()).hexdigest(),'head_sha256':digest(head)})
            # Model, head, references and thresholds are frozen before diagnostic predictions.
            xc,cp,counts=evaluate(model,head,old,cases,refs,a.device)
            xh,hp,_=evaluate(model,head,old,held,refs,a.device)
            _,dp,_=evaluate(model,head,old,dev,refs,a.device)
            with threadpool_limits(limits=1):cs=familiarity(xc,xf)
            results={}
            for scorer in PROTOCOL['serving']:
                choices=[head['classes'][i] for i in cp[scorer]]
                entry=metrics(cases,choices,cs,thresholds)
                entry['official']={'n':len(held),'correct':sum(head['classes'][i]==r['category'] for i,r in zip(hp[scorer],held)),
                    'predictions':[{'id':r['id'],'gold':r['category'],'choice':head['classes'][i]} for i,r in zip(hp[scorer],held)]}
                entry['dev_correct']=sum(head['classes'][i]==r['category'] for i,r in zip(dp[scorer],dev))
                results[scorer]=entry
            times=timing(model,head,old,xf,refs,[r for r in cases if r['slice']=='clean'],a.device)
            del model;gc.collect()
            if a.device=='mps':torch.mps.empty_cache()
            from sentence_transformers import SentenceTransformer
            replay=SentenceTransformer(str(run/'encoder'),device=a.device,trust_remote_code=False).float().eval()
            with np.load(run/'prototypes.npz',allow_pickle=False) as saved:
                reloaded_refs=(torch.tensor(saved['tokens'],device=a.device),torch.tensor(saved['mask'],device=a.device))
            _,rp,_=evaluate(replay,head,old,cases,reloaded_refs,a.device)
            for scorer in PROTOCOL['serving']:
                if list(rp[scorer])!=list(cp[scorer]):raise ValueError('Checkpoint replay differs')
            result={'arm':arm,'seed':seed,'model_parameters':sum(p.numel() for p in replay.parameters()),
                    'head_parameters':len(head['classes'])*385,'head_sha256':digest(head),'manifest':manifest,
                    'training_seconds':training_seconds,'losses':losses,'head_trials':trials,
                    'thresholds':thresholds,'scorers':results,'timing':times,'reference_bank_bytes':xf.nbytes,
                    'prototype_tensor_bytes':refs[0].numel()*4+refs[1].numel(),
                    'prototype_serialized_bytes':(run/'prototypes.npz').stat().st_size,
                    'challenge_scoring_cap_exceeded':sum(n>64 for n in counts),
                    'replay_verified':{'cases':len(cases),'scorers':2},'protocol_sha256':digest(PROTOCOL)}
            write_new(run/'result.json',result);all_results.append(result)
            print(json.dumps({'finished':str(run),'dev':{s:r['dev_correct'] for s,r in results.items()},
                             'official':{s:r['official']['correct'] for s,r in results.items()}}),flush=True)
            del replay,refs,reloaded_refs,xf,xd,xc,xh;gc.collect()
            if a.device=='mps':torch.mps.empty_cache()
    write_new(out/'summary.json',{'protocol':PROTOCOL,'runs':[{'arm':r['arm'],'seed':r['seed'],'head_sha256':r['head_sha256']} for r in all_results],
        'base_model_sha256':digest(old),'fit_rows_sha256':digest(fit),'dev_rows_sha256':digest(dev),
        'challenge_sha256':digest(challenge),'platform':platform.platform(),'device':a.device,
        'packages':{k:importlib.metadata.version(k) for k in ['torch','numpy','sentence-transformers','transformers','scikit-learn']}})


if __name__=='__main__':main()
