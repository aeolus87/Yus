"""One fixed supervised-contrastive pilot; inspected benchmarks are diagnostic only."""
from __future__ import annotations

import argparse
import csv
import hashlib
import io
import json
import random
import time
import urllib.request
from pathlib import Path

from .benchmark import digest, percentile, write_new
from .challenge import load, synchronize
from .familiarity import familiarity
from .train_linear import canonical, probabilities


def contrastive_loss(embeddings, labels, temperature=.1):
    import torch
    z = torch.nn.functional.normalize(embeddings, dim=1)
    logits = z @ z.T / temperature
    diagonal = torch.eye(len(z),device=z.device,dtype=torch.bool)
    positive = (labels[:,None] == labels[None,:]) & ~diagonal
    if not positive.any(dim=1).all():
        raise ValueError('Every anchor needs another same-label example')
    logits = logits.masked_fill(diagonal, -1e9)
    logp = logits - torch.logsumexp(logits,dim=1,keepdim=True)
    return -((logp * positive).sum(dim=1)/positive.sum(dim=1)).mean()


def main():
    import numpy as np
    import torch
    from sklearn.linear_model import LogisticRegression
    from threadpoolctl import threadpool_limits
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--device',default='mps',choices=['cpu','mps','cuda'])
    parser.add_argument('--output-dir',required=True)
    a=parser.parse_args()
    out=Path(a.output_dir)
    out.mkdir(parents=True,exist_ok=False)
    config={'seed':87,'steps':200,'classes_per_batch':16,'examples_per_class':2,
            'learning_rate':2e-5,'weight_decay':.01,'temperature':.1,
            'head_C_grid':[.1,1,10,100],'gate_lower_quantiles':[.01,.05],
            'encoder_selection':'final fixed step only; no challenge-based selection',
            'query_format':'unchanged instruction plus newline plus text'}
    write_new(out/'protocol.json',config)
    old=json.loads(Path('benchmarks/models/banking77-linear-v1.json').read_text())
    old_report=json.loads(Path('benchmarks/results/banking77-linear-v1.json').read_text())
    raw={n:urllib.request.urlopen(old['source']+n,timeout=60).read() for n in ['train.csv','test.csv']}
    for name,b in raw.items():
        if hashlib.sha256(b).hexdigest()!=old_report['source_sha256'][name]:
            raise ValueError('Source digest changed')
    rows={n:list(csv.DictReader(io.StringIO(b.decode()))) for n,b in raw.items()}
    excluded={canonical(r['text']) for r in rows['test.csv']}
    clean=[r for r in rows['train.csv'] if canonical(r['text']) not in excluded]
    fit=[clean[i] for i in old['fit_row_indices_after_dedup']]
    dev=[clean[i] for i in old['dev_row_indices_after_dedup']]
    if {canonical(r['text']) for r in fit}&{canonical(r['text']) for r in dev}:
        raise ValueError('Split overlap')
    random.seed(87); np.random.seed(87); torch.manual_seed(87)
    model=load(old,a.device)
    groups={c:[i for i,r in enumerate(fit) if r['category']==c] for c in old['classes']}
    optimizer=torch.optim.AdamW(model.parameters(),lr=config['learning_rate'],weight_decay=.01)
    rng=random.Random(87)
    model.train()
    losses=[]
    start=time.perf_counter()
    for step in range(config['steps']):
        chosen=rng.sample(old['classes'],16)
        indices=[i for c in chosen for i in rng.sample(groups[c],2)]
        features=model.tokenize([old['query_instruction']+'\n'+fit[i]['text'] for i in indices])
        features={k:v.to(a.device) if isinstance(v,torch.Tensor) else v for k,v in features.items()}
        labels=torch.arange(16,device=a.device).repeat_interleave(2)
        optimizer.zero_grad(set_to_none=True)
        loss=contrastive_loss(model(features)['sentence_embedding'],labels)
        if not torch.isfinite(loss):
            raise RuntimeError('Nonfinite training loss')
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(),1.)
        optimizer.step()
        losses.append(float(loss.detach().cpu()))
        if (step+1)%20==0:
            print(json.dumps({'step':step+1,'loss':losses[-1],'elapsed_seconds':time.perf_counter()-start}),flush=True)
    synchronize(a.device)
    training_seconds=time.perf_counter()-start
    model.eval()
    model.save_pretrained(str(out/'encoder'),safe_serialization=True)
    weights_manifest={str(p.relative_to(out/'encoder')):hashlib.sha256(p.read_bytes()).hexdigest()
                      for p in sorted((out/'encoder').rglob('*')) if p.is_file()}
    def encode(data):
        return model.encode([old['query_instruction']+'\n'+r['text'] for r in data],batch_size=64,
                            normalize_embeddings=True,show_progress_bar=True)
    xf,xd=encode(fit),encode(dev)
    yf,yd=[r['category'] for r in fit],[r['category'] for r in dev]
    trials=[]; best=None
    with threadpool_limits(limits=4):
        for c in config['head_C_grid']:
            head=LogisticRegression(C=c,max_iter=1000).fit(xf,yf)
            accuracy=float(np.mean(head.predict(xd)==yd))
            trials.append({'C':c,'dev_accuracy':accuracy})
            if best is None or accuracy>best[0]:best=accuracy,c,head
    _,c,head=best
    artifact={'scope':'experimental fixed BANKING77 contrastive specialist; no general-decision claim',
              'encoder_directory':str(out/'encoder'),'encoder_files_sha256':weights_manifest,
              'base_model_sha256':digest(old),'query_instruction':old['query_instruction'],
              'classes':head.classes_.tolist(),'coefficients':head.coef_.tolist(),
              'intercept':head.intercept_.tolist(),'temperature':1.,'selected_C':c,
              'protocol':config}
    write_new(out/'head.json',artifact)
    with threadpool_limits(limits=1):dev_scores=familiarity(xd,xf)
    thresholds={str(q):float(np.quantile(dev_scores,q,method='lower')) for q in config['gate_lower_quantiles']}
    write_new(out/'gate.json',{'thresholds':thresholds,'reference_n':len(xf),
                              'reference_source':'original fitting rows only','head_sha256':digest(artifact)})
    # All learned parameters and thresholds are on disk before reading challenge labels.
    challenge=json.loads(Path('benchmarks/challenges/reliability-v1.json').read_text())
    predictions=[]
    with threadpool_limits(limits=1):
        encode([challenge['cases'][0]])
        for case in challenge['cases']:
            synchronize(a.device); t=time.perf_counter()
            v=encode_one(model,old,case['text'])
            p=probabilities(v,artifact)[0]; score=float(familiarity(v,xf)[0])
            synchronize(a.device)
            predictions.append({'id':case['id'],'choice':artifact['classes'][int(p.argmax())],
                                'familiarity':score,'handler_ms':(time.perf_counter()-t)*1000})
    slices={}; gates={}
    for name in sorted({r['slice'] for r in challenge['cases']}):
        pairs=[(r,p) for r,p in zip(challenge['cases'],predictions) if r['slice']==name]
        slices[name]={'n':len(pairs),'correct':sum(r['gold']==p['choice'] for r,p in pairs)}
        for q,threshold in thresholds.items():
            accepted=[(r,p) for r,p in pairs if p['familiarity']>=threshold]
            gates.setdefault(q,{})[name]={'n':len(pairs),'accepted':len(accepted),
                         'rejected':len(pairs)-len(accepted),
                         'accepted_correct':sum(r['gold']==p['choice'] for r,p in accepted)}
    # Repeated official-test data: regression evidence only, never a new untouched test claim.
    ids={p['id'] for p in old_report['predictions']}
    held=[r for i,r in enumerate(rows['test.csv']) if f'banking77-test-{i:04d}' in ids]
    final_p=probabilities(encode(held),artifact)
    final_choices=[artifact['classes'][i] for i in final_p.argmax(axis=1)]
    result={'protocol':config,'base_model_sha256':digest(old),'head_sha256':digest(artifact),
            'challenge_sha256':digest(challenge),'encoder_files_sha256':weights_manifest,
            'training_seconds':training_seconds,'losses':losses,'head_trials':trials,
            'fit_n':len(fit),'dev_n':len(dev),'reference_bytes':xf.nbytes,'device':a.device,
            'thresholds':thresholds,'slices':slices,'gates':gates,'predictions':predictions,
            'repeated_official_test':{'n':len(held),'correct':sum(r['category']==p for r,p in zip(held,final_choices)),
                'predictions':[{'id':case_id,'gold':row['category'],'choice':choice}
                    for case_id,row,choice in zip([f'banking77-test-{i:04d}' for i in range(len(rows['test.csv']))
                        if f'banking77-test-{i:04d}' in ids],held,final_choices)],
                'note':'Previously inspected cohort; regression measurement, not fresh final evidence.'},
            'timing':{'median_ms':percentile([p['handler_ms'] for p in predictions],.5),
                      'p95_ms':percentile([p['handler_ms'] for p in predictions],.95)},
            'limitations':['One seed and one fixed training budget; no architecture novelty.',
                'Inspected AI-authored challenge; human label review outstanding.',
                'No generalization, calibration or conformal guarantee; no production gate selected.']}
    write_new(out/'result.json',result)
    print(json.dumps({k:v for k,v in result.items() if k not in ['predictions','losses','encoder_files_sha256']},indent=2))


def encode_one(model,artifact,text):
    return model.encode([artifact['query_instruction']+'\n'+text],normalize_embeddings=True)


if __name__=='__main__':main()
