"""Frozen four-arm disposable-projector ablation on a synthetic open-set task."""
import argparse
import gc
import hashlib
import importlib.metadata
import json
import random
import time
from pathlib import Path
import numpy as np
from . import adequacy as a
from .projector_data import ROOT,read,sha,partition
from .benchmark import digest,write_new
from .adequacy_evaluate import normalized_scores,evaluate_arrays

FREEZE=Path('benchmarks/models/projector-v1-freeze.json')
SPEC={'arms':['direct_supcon','projected_supcon','direct_hybrid','projected_hybrid'],'seeds':[87,137,2026],
 'steps':1600,'encoder_lr':2e-5,'projector_lr':2e-5,'head_lr':.001,'projector_decay':.01,
 'projector':[384,384,128],'projector_seed_offset':1700001,'hybrid_weight':.1,
 'batch_classes':16,'per_class':2,'clip':1.,'device':'mps','calibration_quantile':.05,
 'primary':['direct_hybrid','projected_hybrid'],'min_useful_gain':.005,'accuracy_ni':.005,'ood_ni':.02,
 'latency_ratio_max':1.05,'bootstrap_samples':2000,'bootstrap_seed':20261101,'cal_resamples':1000,'cal_seed':20261107,
 'intent_cluster_resamples':2000,'intent_seed':20261108,
 'stop':'12fixedruns then audit; no objective/checkpoint/LR/score search, no promotion or compression',
 'scope':'Synthetic Bitext20known/7unknown; related template families may cross splits, public pretraining unknown'}

def code_hash():
    names=['projector_experiment.py','projector_data.py','projector_evaluation.py','projector_timing.py','adequacy.py','adequacy_data.py','adequacy_audit.py','adequacy_evaluate.py','contrastive.py','benchmark.py','challenge.py','models.py','train_linear.py','familiarity.py']
    return digest({n:sha(Path(__file__).parent/n) for n in names})

def check():
    f=read(FREEZE)
    if f['spec']!=SPEC or f['implementation_sha256']!=code_hash() or f['manifest_sha256']!=digest(read(ROOT/'manifest.json')) or f['brief_sha256']!=sha('benchmarks/PROJECTOR_V1_BRIEF.md'):raise ValueError('Experiment freeze differs')
    return f

def tensor_fingerprint(model):
    return digest({k:{'shape':list(v.shape),'dtype':str(v.dtype),'sha256':hashlib.sha256(v.detach().cpu().contiguous().numpy().tobytes()).hexdigest()} for k,v in model.state_dict().items()})

def components(old,warm,arm,seed):
    import torch
    model=a.load(old,'mps');head=a.linear(warm,'mps');g=None
    if arm.startswith('projected'):
        with torch.random.fork_rng(devices=[]):
            torch.manual_seed(seed+SPEC['projector_seed_offset'])
            g=torch.nn.Sequential(torch.nn.Linear(384,384),torch.nn.ReLU(),torch.nn.Linear(384,128)).to('mps')
    torch.manual_seed(seed)
    groups=[{'params':model.parameters(),'lr':2e-5,'weight_decay':.01}]
    if arm.endswith('hybrid'):groups.append({'params':head.parameters(),'lr':.001,'weight_decay':0.})
    if g is not None:groups.append({'params':g.parameters(),'lr':2e-5,'weight_decay':.01})
    return model,head,g,torch.optim.AdamW(groups,fused=True)

def loss(raw,head,g,y,arm):
    import torch
    import torch.nn.functional as F
    sc=a.contrastive_loss(g(raw) if g is not None else raw,y)
    z=head(raw);ce=F.cross_entropy(z,y) if arm.endswith('hybrid') else torch.zeros((),device=raw.device)
    return (ce+.1*sc if arm.endswith('hybrid') else sc),ce,sc,z

def norm(module):
    import torch
    if module is None:return 0.
    values=[p.grad.detach().norm() for p in module.parameters() if p.grad is not None]
    return float(torch.stack(values).norm().cpu()) if values else 0.

def train():
    import torch
    from safetensors.torch import save_file
    f=check();old=a.base_artifact();fit=partition('fit');dev=partition('selection');classes=read(ROOT/'manifest.json')['known_classes']
    model=a.load(old,'mps');base_fp=tensor_fingerprint(model);schema={k:list(v.shape) for k,v in model.state_dict().items()}
    x=a.encode(model,a.Cache(model,'projector',fit),'mps');warm=a.warm_head(x,[r['category'] for r in fit],classes)
    write_new(ROOT/'initialization.json',{'fingerprint':base_fp,'schema':schema,'encoder_parameters':sum(p.numel() for p in model.parameters()),'base_artifact_sha256':digest(old)})
    write_new(ROOT/'warm.json',warm);del model,x;gc.collect();torch.mps.empty_cache()
    # Same fitting-only overfit smoke for both hybrid variants, never used as initialization.
    ix=[i for c in classes[:8] for i in [j for j,r in enumerate(fit) if r['category']==c][:2]]
    yy=torch.tensor([classes.index(fit[i]['category']) for i in ix],device='mps');smokes={}
    for arm in ['direct_hybrid','projected_hybrid']:
        model,head,g,opt=components(old,warm,arm,3);cache=a.Cache(model,'projector',[fit[i] for i in ix]);features=cache.batch(list(range(16)),'mps')
        with torch.no_grad():initial=float(torch.nn.functional.cross_entropy(head(a.raw_forward(model,features)),yy).cpu())
        model.train();encoder_norm=[];projector_norm=[]
        for _ in range(40):
            opt.zero_grad(set_to_none=True);total,ce,sc,z=loss(a.raw_forward(model,features),head,g,yy,arm);total.backward()
            encoder_norm.append(norm(model));projector_norm.append(norm(g));params=[p for group in opt.param_groups for p in group['params']]
            n=torch.nn.utils.clip_grad_norm_(params,1.)
            if not torch.isfinite(total) or not torch.isfinite(n):raise ValueError('Smoke nonfinite')
            opt.step()
        model.eval()
        with torch.no_grad():
            z=head(a.raw_forward(model,features));final=float(torch.nn.functional.cross_entropy(z,yy).cpu());acc=float((z.argmax(1)==yy).float().mean().cpu())
        passed=acc>=.95 and (final<initial or initial<.02) and max(encoder_norm)>0 and (g is None or max(projector_norm)>0)
        smokes[arm]={'initial_ce':initial,'final_ce':final,'accuracy':acc,'max_encoder_grad':max(encoder_norm),'max_projector_grad':max(projector_norm),'passed':passed}
        if not passed:raise ValueError('Smoke failed: '+json.dumps(smokes))
        del model,head,g,opt;gc.collect();torch.mps.empty_cache()
    write_new(ROOT/'smoke.json',smokes);jobs=[]
    groups={c:[i for i,r in enumerate(fit) if r['category']==c] for c in classes};mapping={c:i for i,c in enumerate(classes)}
    for turn,seed in enumerate(SPEC['seeds']):
        for arm in SPEC['arms'][turn:]+SPEC['arms'][:turn]:
            path=ROOT/(arm+'-'+str(seed));path.mkdir();model,head,g,opt=components(old,warm,arm,seed)
            if tensor_fingerprint(model)!=base_fp:raise ValueError('Initial pretrained tensors differ')
            cache=a.Cache(model,'projector',fit);dc=a.Cache(model,'projector',dev);rng=random.Random(seed);torch.manual_seed(seed);model.train();history=[];seconds=0.
            for step in range(1,1601):
                ix=[i for c in rng.sample(classes,16) for i in rng.sample(groups[c],2)];yy=torch.tensor([mapping[fit[i]['category']] for i in ix],device='mps')
                a.synchronize('mps');start=time.perf_counter();opt.zero_grad(set_to_none=True)
                total,ce,sc,z=loss(a.raw_forward(model,cache.batch(ix,'mps')),head,g,yy,arm)
                if not torch.isfinite(total):raise ValueError('Nonfinite loss')
                total.backward();en,pn,hn=norm(model),norm(g),norm(head) if arm.endswith('hybrid') else 0.
                active=[p for group in opt.param_groups for p in group['params']];gn=torch.nn.utils.clip_grad_norm_(active,1.)
                if not torch.isfinite(gn) or not np.isfinite([en,pn,hn]).all():raise ValueError('Nonfinite gradient')
                opt.step();a.synchronize('mps');seconds+=time.perf_counter()-start
                history.append({'step':step,'loss':float(total.detach().cpu()),'ce':float(ce.detach().cpu()),'supcon':float(sc.detach().cpu()),'encoder_gradient':en,'projector_gradient':pn,'head_gradient':hn,'global_gradient':float(gn.cpu())})
                if step%200==0:print(json.dumps({'arm':arm,'seed':seed,'step':step,'optimization_seconds':seconds}),flush=True)
            checkpoint=path/'encoder.safetensors';weight_sha=a.save_weights(model,checkpoint)
            export_schema={k:list(v.shape) for k,v in model.state_dict().items()}
            if export_schema!=schema:raise ValueError('Export schema differs')
            if g is not None:save_file({k:v.detach().cpu().contiguous() for k,v in g.state_dict().items()},str(path/'training-projector.safetensors'))
            xf=a.encode(model,cache,'mps');xd=a.encode(model,dc,'mps');probe,trials,score=a.probe(xf,[r['category'] for r in fit],xd,[r['category'] for r in dev],classes)
            z=xd@np.asarray(probe['coefficients']).T+np.asarray(probe['intercept'])
            np.savez_compressed(path/'selection-features.npz',features=xd,logits=z)
            record={'arm':arm,'seed':seed,'steps':1600,'optimization_seconds':seconds,'history':history,'initial_fingerprint':base_fp,
                'fit_rows_sha256':digest(fit),'selection_rows_sha256':digest(dev),'trials':trials,'selection_accuracy':score,
                'selection_predictions':[{'id':r['id'],'text_sha256':digest(r['text']),'gold':r['category'],'choice':classes[int(i)]} for r,i in zip(dev,z.argmax(1))],
                'export_schema_sha256':digest(export_schema),'projector_training_parameters':sum(p.numel() for p in g.parameters()) if g is not None else 0,
                'training_projector_sha256':sha(path/'training-projector.safetensors') if g is not None else None,
                'selection_arrays_sha256':sha(path/'selection-features.npz'),'probe_sha256':digest(probe),'encoder_sha256':weight_sha}
            write_new(path/'training.json',record);write_new(path/'probe.json',probe)
            jobs.append({'id':arm+'-'+str(seed),'arm':arm,'seed':seed,'weights':str(checkpoint),'weights_sha256':weight_sha,'probe':probe,'probe_sha256':digest(probe),'native':None,'task':'projector','training_sha256':digest(record)})
            print(json.dumps({'completed':arm,'seed':seed,'selection_accuracy':score}),flush=True)
            del model,head,g,opt,xf,xd;gc.collect();torch.mps.empty_cache()
    write_new(ROOT/'choices-sealed.json',{'freeze_sha256':digest(f),'jobs':jobs,'calibration_opened':False,'final_opened':False,
        'packages':{n:importlib.metadata.version(n) for n in ['torch','numpy','sentence-transformers','transformers','scikit-learn']}})

def choices():
    f=check();c=read(ROOT/'choices-sealed.json')
    if c['freeze_sha256']!=digest(f) or len(c['jobs'])!=12 or {(j['arm'],j['seed']) for j in c['jobs']}!={(a,s) for a in SPEC['arms'] for s in SPEC['seeds']}:raise ValueError('Choice seal differs')
    for j in c['jobs']:
        p=Path(j['weights']).parent
        if sha(j['weights'])!=j['weights_sha256'] or digest(j['probe'])!=j['probe_sha256'] or digest(read(p/'training.json'))!=j['training_sha256']:raise ValueError('Selected model/head changed')
    return c

def model(j):
    if sha(j['weights'])!=j['weights_sha256']:raise ValueError('Weights changed')
    m=a.restore(j['weights'],'mps');schema={k:list(v.shape) for k,v in m.state_dict().items()}
    if schema!=read(ROOT/'initialization.json')['schema']:raise ValueError('Serving schema differs')
    return m

def calibrate():
    import torch
    c=choices();fit=partition('fit');cal=partition('calibration');out=ROOT/'calibration';out.mkdir();records=[]
    for j in c['jobs']:
        m=model(j);xf=a.encode(m,a.Cache(m,'projector',fit),'mps');xc=a.encode(m,a.Cache(m,'projector',cal),'mps');scores=normalized_scores(xc,xf)
        p=out/(j['id']+'.npz');np.savez_compressed(p,fit=xf,calibration=xc,scores=scores)
        records.append({'job_id':j['id'],'job_sha256':digest(j),'threshold':float(np.quantile(scores,.05,method='lower')),'features_sha256':sha(p),'fit_rows_sha256':digest(fit),'cal_rows_sha256':digest(cal)})
        del m,xf,xc;gc.collect();torch.mps.empty_cache()
    write_new(ROOT/'calibration-sealed.json',{'choices_sha256':digest(c),'records':records,'final_opened':False})

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('stage',choices=['train','calibrate']);args=p.parse_args();{'train':train,'calibrate':calibrate}[args.stage]()
