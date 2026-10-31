"""Matched shallow-reader and factorized-embedding experiments, not release selection."""
from __future__ import annotations

import argparse
import csv
import gc
import hashlib
import importlib.metadata
import io
import json
import platform
import random
import time
import urllib.request
from pathlib import Path

from .benchmark import digest, percentile, write_new
from .challenge import load, synchronize
from .familiarity import familiarity
from .train_linear import canonical, probabilities

PROTOCOL = {
    'seeds':[87,137,2026], 'steps':200, 'batch_size':32,
    'classes_per_batch':16, 'examples_per_class':2,
    'learning_rate':2e-5, 'training_head_learning_rate':1e-3, 'weight_decay':.01, 'clip_norm':1.,
    'student_layers':[0,2,4], 'embedding_rank':64,
    'arms':['gold','distilled','factor64_distilled'],
    'objective':'gold CE; distilled adds KL(teacher||student) times T^2, equal weight',
    'distillation_temperature':2., 'head_C_grid':[.1,1,10,100],
    'gate_lower_quantiles':[.01,.05],
    'teacher':'saved contrastive-v1b reader and its selected head; fit-row logits only',
    'checkpoint_selection':'final fixed step; no early stopping or test-based selection',
    'evaluation':'existing inspected challenge and official cohort, diagnostic only',
    'timing':'same process, sequential models, one BLAS thread, batch-one, 3 repeats of 77 clean requests',
}

FEATURE_PROTOCOL = dict(PROTOCOL, arms=['contrastive','feature_distilled','factor64_feature_distilled'],
    objective='supervised contrastive; feature-distilled adds mean(1-cosine(student,teacher)), weight 1',
    training_head_learning_rate=None, distillation_temperature=None,
    teacher='saved contrastive-v1b normalized fitting-row embeddings',
    followup_reason='Separate shallow architecture from CE/KL short-budget recipe; original diagnostics already inspected')


def factors(weight, rank):
    """CPU SVD initialization: E ~= code @ projection.T."""
    import torch
    if weight.ndim!=2 or not 0<rank<=min(weight.shape):
        raise ValueError('Invalid embedding rank')
    u,s,vh=torch.linalg.svd(weight.detach().cpu().float(),full_matrices=False)
    return (u[:,:rank]*s[:rank]), vh[:rank].T.contiguous()


def install_factor(model, rank, initial=None):
    import torch
    from torch import nn
    class FactorizedEmbedding(nn.Module):
        def __init__(self,original):
            super().__init__()
            self.codes=nn.Embedding(original.num_embeddings,rank,padding_idx=original.padding_idx)
            self.projection=nn.Linear(rank,original.embedding_dim,bias=False)
            self.to(device=original.weight.device,dtype=original.weight.dtype)
            if initial is not None:
                with torch.no_grad():
                    self.codes.weight.copy_(initial[0])
                    self.projection.weight.copy_(initial[1])
        def forward(self,input_ids):
            return self.projection(self.codes(input_ids))
    embeddings=model[0].auto_model.embeddings
    embeddings.word_embeddings=FactorizedEmbedding(embeddings.word_embeddings)


def student(old,device,arm,initial=None):
    import torch
    model=load(old,device)
    backbone=model[0].auto_model
    backbone.encoder.layer=torch.nn.ModuleList([backbone.encoder.layer[i] for i in PROTOCOL['student_layers']])
    backbone.config.num_hidden_layers=len(PROTOCOL['student_layers'])
    if arm.startswith('factor64_'):install_factor(model,64,initial)
    return model


def kd_loss(logits,teacher_logits,temperature=2.):
    import torch.nn.functional as F
    return F.kl_div(F.log_softmax(logits/temperature,dim=-1),
                    F.softmax(teacher_logits/temperature,dim=-1),reduction='batchmean')*temperature**2


def data(old):
    report=json.loads(Path('benchmarks/results/banking77-linear-v1.json').read_text())
    raw={name:urllib.request.urlopen(old['source']+name,timeout=60).read() for name in ['train.csv','test.csv']}
    for name,b in raw.items():
        if hashlib.sha256(b).hexdigest()!=report['source_sha256'][name]:raise ValueError('Source mismatch')
    rows={name:list(csv.DictReader(io.StringIO(b.decode()))) for name,b in raw.items()}
    excluded={canonical(r['text']) for r in rows['test.csv']}
    clean=[r for r in rows['train.csv'] if canonical(r['text']) not in excluded]
    fit=[clean[i] for i in old['fit_row_indices_after_dedup']]
    dev=[clean[i] for i in old['dev_row_indices_after_dedup']]
    if {canonical(r['text']) for r in fit}&{canonical(r['text']) for r in dev}:raise ValueError('Split leakage')
    ids={p['id'] for p in report['predictions']}
    held=[dict(r,id=f'banking77-test-{i:04d}') for i,r in enumerate(rows['test.csv']) if f'banking77-test-{i:04d}' in ids]
    return fit,dev,held


def encode(model,old,rows):
    return model.encode([old['query_instruction']+'\n'+r['text'] for r in rows],
                        normalize_embeddings=True,batch_size=64,show_progress_bar=False)


def evaluate(model,head,old,fit,dev,held,cases,device):
    import numpy as np
    from threadpoolctl import threadpool_limits
    xf,xd,xc,xh=[encode(model,old,rows) for rows in [fit,dev,cases,held]]
    with threadpool_limits(limits=1):
        ds=familiarity(xd,xf); cs=familiarity(xc,xf)
        pc=probabilities(xc,head); ph=probabilities(xh,head)
    thresholds={str(q):float(np.quantile(ds,q,method='lower')) for q in PROTOCOL['gate_lower_quantiles']}
    choice=[head['classes'][i] for i in pc.argmax(axis=1)]
    hc=[head['classes'][i] for i in ph.argmax(axis=1)]
    slices={}; gates={}
    for name in sorted({c['slice'] for c in cases}):
        ix=[i for i,c in enumerate(cases) if c['slice']==name]
        slices[name]={'n':len(ix),'correct':sum(choice[i]==cases[i]['gold'] for i in ix)}
        for q,t in thresholds.items():
            accepted=[i for i in ix if cs[i]>=t]
            gates.setdefault(q,{})[name]={'n':len(ix),'accepted':len(accepted),'rejected':len(ix)-len(accepted),
                            'accepted_correct':sum(choice[i]==cases[i]['gold'] for i in accepted)}
    timing={}
    clean=[c for c in cases if c['slice']=='clean']
    # Same input order and handler for teacher and every student; no inference workloads overlap.
    with threadpool_limits(limits=1):
        for c in clean[:3]:
            v=encode(model,old,[c]); probabilities(v,head); familiarity(v,xf)
        for repeat in range(3):
            encoder_ms=[]; full_ms=[]
            for c in clean:
                synchronize(device); start=time.perf_counter()
                v=encode(model,old,[c]); synchronize(device)
                encoder_ms.append((time.perf_counter()-start)*1000)
                probabilities(v,head); familiarity(v,xf); synchronize(device)
                full_ms.append((time.perf_counter()-start)*1000)
            timing[str(repeat)]={'n':len(clean),'encoder_median_ms':percentile(encoder_ms,.5),
                'full_median_ms':percentile(full_ms,.5),'full_p95_ms':percentile(full_ms,.95)}
    return {'thresholds':thresholds,'slices':slices,'gates':gates,'timing':timing,
            'reference_bytes':xf.nbytes,'official':{'n':len(held),'correct':sum(r['category']==p for r,p in zip(held,hc)),
                'predictions':[{'id':r['id'],'gold':r['category'],'choice':p} for r,p in zip(held,hc)]},
            'challenge_predictions':[{'id':c['id'],'choice':p,'familiarity':float(s)} for c,p,s in zip(cases,choice,cs)]}


def main():
    global PROTOCOL
    import numpy as np
    import torch
    from safetensors.torch import save_file,load_file
    from sentence_transformers import SentenceTransformer
    from sklearn.linear_model import LogisticRegression
    from threadpoolctl import threadpool_limits
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output-dir',required=True)
    parser.add_argument('--device',default='mps',choices=['cpu','mps','cuda'])
    parser.add_argument('--family',choices=['logits','features'],default='logits')
    a=parser.parse_args()
    if a.family=='features':PROTOCOL=FEATURE_PROTOCOL
    out=Path(a.output_dir); out.mkdir(parents=True,exist_ok=False)
    write_new(out/'protocol.json',PROTOCOL)
    old=json.loads(Path('benchmarks/models/banking77-linear-v1.json').read_text())
    teacher_head=json.loads(Path('benchmarks/models/contrastive-v1-head.json').read_text())
    for name,h in teacher_head['encoder_files_sha256'].items():
        if hashlib.sha256((Path(teacher_head['encoder_directory'])/name).read_bytes()).hexdigest()!=h:
            raise ValueError('Teacher checkpoint changed')
    fit,dev,held=data(old)
    challenge=json.loads(Path('benchmarks/challenges/reliability-v1.json').read_text()); cases=challenge['cases']
    teacher=SentenceTransformer(teacher_head['encoder_directory'],device=a.device,trust_remote_code=False).float().eval()
    tx=encode(teacher,old,fit)
    teacher_logits=(tx@np.asarray(teacher_head['coefficients']).T+np.asarray(teacher_head['intercept'])).astype('float32')
    teacher_logits/=teacher_head['temperature']
    teacher_result=evaluate(teacher,teacher_head,old,fit,dev,held,cases,a.device)
    teacher_result['model_parameters']=sum(p.numel() for p in teacher.parameters())+len(teacher_head['classes'])*385
    write_new(out/'teacher.json',teacher_result)
    del teacher;gc.collect()
    if a.device=='mps':torch.mps.empty_cache()
    baseline=load(old,'cpu')
    with threadpool_limits(limits=4):initial=factors(baseline[0].auto_model.embeddings.word_embeddings.weight,64)
    del baseline; gc.collect()
    labels={c:i for i,c in enumerate(old['classes'])}
    groups={c:[i for i,r in enumerate(fit) if r['category']==c] for c in old['classes']}
    target=torch.tensor([labels[r['category']] for r in fit],device=a.device)
    teacher_logits=torch.tensor(teacher_logits,device=a.device)
    teacher_features=torch.tensor(tx,device=a.device)
    summary=[]
    for seed in PROTOCOL['seeds']:
        for arm in PROTOCOL['arms']:
            run=out/f'{arm}-{seed}';run.mkdir()
            torch.manual_seed(seed);np.random.seed(seed)
            model=student(old,a.device,arm,initial)
            torch.manual_seed(seed)
            head_train=torch.nn.Linear(384,77).to(a.device)
            parameter_groups=[{'params':model.parameters(),'lr':PROTOCOL['learning_rate']}]
            if a.family=='logits':
                parameter_groups.append({'params':head_train.parameters(),'lr':PROTOCOL['training_head_learning_rate']})
            optimizer=torch.optim.AdamW(parameter_groups,weight_decay=PROTOCOL['weight_decay'])
            rng=random.Random(seed);torch.manual_seed(seed)
            losses=[];model.train();started=time.perf_counter()
            for step in range(PROTOCOL['steps']):
                chosen=rng.sample(old['classes'],16)
                ix=[i for c in chosen for i in rng.sample(groups[c],2)]
                features=model.tokenize([old['query_instruction']+'\n'+fit[i]['text'] for i in ix])
                features={k:v.to(a.device) if isinstance(v,torch.Tensor) else v for k,v in features.items()}
                optimizer.zero_grad(set_to_none=True)
                embeddings=torch.nn.functional.normalize(model(features)['sentence_embedding'],dim=1)
                if a.family=='features':
                    from .contrastive import contrastive_loss
                    loss=contrastive_loss(embeddings,target[ix])
                    if arm!='contrastive':
                        loss=loss+(1-(embeddings*teacher_features[ix]).sum(dim=1)).mean()
                else:
                    logits=head_train(embeddings)
                    loss=torch.nn.functional.cross_entropy(logits,target[ix])
                    if arm!='gold':loss=loss+kd_loss(logits,teacher_logits[ix],PROTOCOL['distillation_temperature'])
                if not torch.isfinite(loss):raise RuntimeError('Nonfinite loss')
                loss.backward();torch.nn.utils.clip_grad_norm_(list(model.parameters())+list(head_train.parameters()),1.)
                optimizer.step();losses.append(float(loss.detach().cpu()))
                if (step+1)%50==0:print(json.dumps({'arm':arm,'seed':seed,'step':step+1,'loss':losses[-1]}),flush=True)
            synchronize(a.device);training_seconds=time.perf_counter()-started
            del optimizer,head_train;model.eval();gc.collect()
            xf,xd=encode(model,old,fit),encode(model,old,dev)
            trials=[];best=None
            with threadpool_limits(limits=4):
                for c in PROTOCOL['head_C_grid']:
                    h=LogisticRegression(C=c,max_iter=1000).fit(xf,[r['category'] for r in fit])
                    accuracy=float(np.mean(h.predict(xd)==[r['category'] for r in dev]))
                    trials.append({'C':c,'dev_accuracy':accuracy})
                    if best is None or accuracy>best[0]:best=accuracy,c,h
            _,c,h=best
            head={'classes':h.classes_.tolist(),'coefficients':h.coef_.tolist(),'intercept':h.intercept_.tolist(),
                  'temperature':1.,'query_instruction':old['query_instruction'],'arm':arm,'seed':seed,'C':c,
                  'base_model_sha256':digest(old),'layers':PROTOCOL['student_layers'],
                  'rank':64 if arm.startswith('factor64_') else None}
            save_file({k:v.detach().cpu().contiguous() for k,v in model.state_dict().items()},str(run/'encoder.safetensors'))
            head['weights_sha256']=hashlib.sha256((run/'encoder.safetensors').read_bytes()).hexdigest()
            write_new(run/'head.json',head)
            result=evaluate(model,head,old,fit,dev,held,cases,a.device)
            # Verify safe checkpoint reconstruction rather than trusting an in-memory-only model.
            reloaded=student(old,a.device,arm)
            reloaded.load_state_dict(load_file(str(run/'encoder.safetensors')));reloaded.eval()
            replay=probabilities(encode(reloaded,old,cases),head).argmax(axis=1)
            expected=[head['classes'].index(p['choice']) for p in result['challenge_predictions']]
            if list(replay)!=expected:raise ValueError('Checkpoint replay differs')
            result.update(arm=arm,seed=seed,training_seconds=training_seconds,losses=losses,head_trials=trials,
                model_parameters=sum(p.numel() for p in model.parameters())+77*385,
                tensor_weight_bytes=sum(p.numel()*p.element_size() for p in model.parameters())+77*385*4,
                checkpoint_bytes=(run/'encoder.safetensors').stat().st_size,head_sha256=digest(head),
                replay_verified=len(cases),protocol_sha256=digest(PROTOCOL))
            write_new(run/'result.json',result)
            summary.append({'arm':arm,'seed':seed,'official_correct':result['official']['correct'],
                    'slices':result['slices'],'gates':result['gates'],'timing':result['timing'],
                    'model_parameters':result['model_parameters']})
            print(json.dumps(summary[-1]),flush=True)
            del model,reloaded,xf,xd;gc.collect()
            if a.device=='mps':torch.mps.empty_cache()
    write_new(out/'summary.json',{'protocol':PROTOCOL,'runs':summary,'teacher_head_sha256':digest(teacher_head),
        'base_model_sha256':digest(old),'challenge_sha256':digest(challenge),'fit_rows_sha256':digest(fit),
        'dev_rows_sha256':digest(dev),'platform':platform.platform(),'device':a.device,
        'packages':{k:importlib.metadata.version(k) for k in ['torch','numpy','transformers','sentence-transformers','scikit-learn']},
        'limitations':['Inspected public cohort and AI-authored challenge, not fresh final data.',
            'Same step count, not equal compute; teacher targets cached on fitting rows it previously saw.',
            'Logit family uses normalized-vector linear training heads; feature family uses contrastive loss. Deployment heads refitted.',
            'Fixed sequential run order may affect thermal/cache conditions; timings are local, not production guarantees.',
            'No peak memory or startup measurement in this experiment.']})


if __name__=='__main__':main()
