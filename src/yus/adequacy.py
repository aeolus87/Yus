"""Development-only optimization panel. Never opens calibration or lockbox rows."""
import argparse
import gc
import hashlib
import json
import platform
import random
import time
import warnings
from pathlib import Path

from .adequacy_data import partition
from .benchmark import digest,write_new
from .challenge import load,synchronize
from .contrastive import contrastive_loss

PROTOCOL={'tasks':['banking77','clinc150'],'objectives':['supcon','ce','hybrid'],
    'seeds':[87,137,2026],'screen_seed':7,'screen_rates':[2e-5,5e-5], 'screen_steps':400,
    'checkpoints':[200,400,800,1600],'head_C_grid':[.1,1,10,100],
    'head_lr':.001,'hybrid_weight':.1,'temperature':.1,'encoder_decay':.01,
    'clip':1.,'batch_classes':16,'per_class':2,'head_initialization':'fit-only raw logistic C=1',
    'optimizer':'AdamW, fused on MPS/CUDA; standard CPU; same setting in every arm',
    'probe_max_iter':5000,'probe_nonconvergence':'record warnings and exclude candidate; warm C=1 failure blocks',
    'checkpoint_selection':'one common step across seeds by mean selection-probe accuracy; earlier wins ties',
    'screen_selection':'per task/objective selection-probe accuracy; smaller LR wins ties',
    'calibration_quantile':.05,'bootstrap_samples':2000,'bootstrap_seed':20261101,
    'brief':'benchmarks/ADEQUACY_V1_BRIEF.md','data_root':'benchmarks/runs/adequacy-v1-data'}


def instruction(task):
    return 'Choose the '+('banking ' if task=='banking77' else '')+'support intent that best describes this customer request.'


def raw_forward(model,features):
    out=model(features)
    tokens=out['token_embeddings'];mask=features['attention_mask'].to(tokens.dtype)
    return (tokens*mask[:,:,None]).sum(dim=1)/mask.sum(dim=1)[:,None]


class Cache:
    def __init__(self,model,task,rows):
        self.features=model[0].tokenizer([instruction(task)+'\n'+r['text'] for r in rows],
            padding=True,truncation=True,max_length=256,return_tensors='pt')
    def batch(self,ix,device):
        cropped={k:v[ix] for k,v in self.features.items()}
        length=int(cropped['attention_mask'].sum(dim=1).max())
        return {k:v[:,:length].to(device) for k,v in cropped.items()}


def encode(model,cache,device):
    import numpy as np
    import torch
    model.eval();parts=[]
    with torch.inference_mode():
        for start in range(0,len(cache.features['input_ids']),64):
            raw=raw_forward(model,cache.batch(list(range(start,min(start+64,len(cache.features['input_ids'])))),device))
            parts.append(raw.cpu().numpy())
    return np.concatenate(parts)


def probe(x,y,selection,selection_y,classes):
    import numpy as np
    from sklearn.linear_model import LogisticRegression
    from sklearn.exceptions import ConvergenceWarning
    from threadpoolctl import threadpool_limits
    trials=[];best=None
    with threadpool_limits(limits=4):
        for c in PROTOCOL['head_C_grid']:
            with warnings.catch_warnings(record=True) as observed:
                warnings.simplefilter('always')
                h=LogisticRegression(C=c,max_iter=5000).fit(x,y)
            converged=not any(issubclass(w.category,ConvergenceWarning) for w in observed) and max(h.n_iter_)<5000
            acc=float(np.mean(h.predict(selection)==selection_y))
            trials.append({'C':c,'selection_accuracy':acc,'iterations':h.n_iter_.tolist(),
                'converged':bool(converged),'warnings':[str(w.message) for w in observed]})
            if converged and (best is None or acc>best[0]):best=acc,c,h
    if best is None:raise ValueError('All probe candidates failed convergence')
    acc,c,h=best
    if list(h.classes_)!=classes:raise ValueError('Probe class mapping differs')
    return {'classes':classes,'coefficients':h.coef_.tolist(),'intercept':h.intercept_.tolist(),
            'temperature':1.,'selected_C':c,'feature_format':'raw attention-mean token embeddings'},trials,acc


def base_artifact():
    result=json.loads(Path('benchmarks/models/banking77-linear-v1.json').read_text())
    if digest(result)!='38f69b9006b030efe8bd05f98ddddb50328595252ea9bda216e4f0e3982f3996':
        raise ValueError('Frozen pretrained model configuration artifact changed')
    return result


def implementation_digest():
    names=['adequacy.py','adequacy_data.py','adequacy_baselines.py','contrastive.py','benchmark.py','models.py','challenge.py','train_linear.py']
    return digest({name:hashlib.sha256((Path(__file__).parent/name).read_bytes()).hexdigest() for name in names})


def save_weights(model,path):
    from safetensors.torch import save_file
    save_file({k:v.detach().cpu().contiguous() for k,v in model.state_dict().items()},str(path))
    return hashlib.sha256(path.read_bytes()).hexdigest()


def restore(path,device):
    from safetensors.torch import load_file
    model=load(base_artifact(),device)
    model.load_state_dict(load_file(str(path)));model.eval()
    return model


def warm_head(x,y,classes):
    from sklearn.linear_model import LogisticRegression
    from threadpoolctl import threadpool_limits
    from sklearn.exceptions import ConvergenceWarning
    with threadpool_limits(limits=4),warnings.catch_warnings(record=True) as observed:
        warnings.simplefilter('always');h=LogisticRegression(C=1,max_iter=5000).fit(x,y)
    if any(issubclass(w.category,ConvergenceWarning) for w in observed) or max(h.n_iter_)>=5000:
        raise ValueError('Warm head did not converge')
    if list(h.classes_)!=classes:raise ValueError('Warm head mapping differs')
    return {'classes':classes,'coefficients':h.coef_.tolist(),'intercept':h.intercept_.tolist(),'temperature':1.,
            'iterations':h.n_iter_.tolist(),'warnings':[str(w.message) for w in observed]}


def linear(warm,device):
    import torch
    h=torch.nn.Linear(384,len(warm['classes'])).to(device)
    with torch.no_grad():
        h.weight.copy_(torch.tensor(warm['coefficients'],device=device));h.bias.copy_(torch.tensor(warm['intercept'],device=device))
    return h


def objective(raw,head,y,kind):
    import torch
    import torch.nn.functional as F
    z=F.normalize(raw,dim=1)
    sc=contrastive_loss(z,y) if kind!='ce' else torch.zeros((),device=raw.device)
    logits=head(raw)
    ce=F.cross_entropy(logits,y) if kind!='supcon' else torch.zeros((),device=raw.device)
    total=sc if kind=='supcon' else ce if kind=='ce' else ce+.1*sc
    return total,ce,sc,logits


def optimizer_for(model,head,kind,rate,device):
    import torch
    groups=[{'params':model.parameters(),'lr':rate,'weight_decay':.01}]
    if kind!='supcon':groups.append({'params':head.parameters(),'lr':.001,'weight_decay':0.})
    return torch.optim.AdamW(groups,fused=device in ['mps','cuda'])


def smoke(old,task,fit,warm,device):
    import torch
    groups={c:[i for i,r in enumerate(fit) if r['category']==c] for c in warm['classes']}
    selected=warm['classes'][:8];ix=[i for c in selected for i in groups[c][:2]]
    mapping={c:i for i,c in enumerate(warm['classes'])}
    y=torch.tensor([mapping[fit[i]['category']] for i in ix],device=device)
    results={}
    for kind in ['ce','hybrid']:
        model=load(old,device);torch.manual_seed(3);head=linear(warm,device)
        cache=Cache(model,task,[fit[i] for i in ix]);features=cache.batch(list(range(16)),device)
        model.eval()
        with torch.no_grad():initial=float(torch.nn.functional.cross_entropy(head(raw_forward(model,features)),y).cpu())
        opt=optimizer_for(model,head,kind,2e-5,device);model.train();norms=[];encoder_norms=[]
        for _ in range(40):
            opt.zero_grad(set_to_none=True);loss,_,_,_=objective(raw_forward(model,features),head,y,kind)
            loss.backward()
            encoder_norm=torch.stack([p.grad.detach().norm() for p in model.parameters() if p.grad is not None]).norm()
            if not torch.isfinite(encoder_norm):raise ValueError('Smoke nonfinite encoder gradients')
            encoder_norms.append(float(encoder_norm.cpu()))
            norm=torch.nn.utils.clip_grad_norm_(list(model.parameters())+list(head.parameters()),1.)
            if not torch.isfinite(norm):raise ValueError('Smoke nonfinite gradients')
            norms.append(float(norm.cpu()));opt.step()
        model.eval()
        with torch.no_grad():
            logits=head(raw_forward(model,features));final=float(torch.nn.functional.cross_entropy(logits,y).cpu())
            acc=float((logits.argmax(dim=1)==y).float().mean().cpu())
        passed=acc>=.95 and (final<initial or initial<.02) and max(encoder_norms)>0
        results[kind]={'initial_ce':initial,'final_ce':final,'accuracy':acc,'max_gradient_norm':max(norms),
                      'max_encoder_gradient_norm':max(encoder_norms),'passed':passed}
        del model,opt,head;gc.collect()
        if device=='mps':torch.mps.empty_cache()
    if not all(r['passed'] for r in results.values()):raise ValueError('Smoke failed: '+json.dumps(results))
    return results


def trajectory(old,task,fit,selection,classes,warm,kind,seed,rate,checkpoints,path,device):
    import numpy as np
    import torch
    path.mkdir(parents=True,exist_ok=False)
    model=load(old,device);torch.manual_seed(seed);np.random.seed(seed)
    head=linear(warm,device);torch.manual_seed(seed)
    fit_cache=Cache(model,task,fit);dev_cache=Cache(model,task,selection)
    groups={c:[i for i,r in enumerate(fit) if r['category']==c] for c in classes}
    labels={c:i for i,c in enumerate(classes)};rng=random.Random(seed)
    opt=optimizer_for(model,head,kind,rate,device);model.train();history=[];saved=[]
    started=time.perf_counter();optimization_seconds=0.
    for step in range(1,max(checkpoints)+1):
        sample=rng.sample(classes,16);ix=[i for c in sample for i in rng.sample(groups[c],2)]
        y=torch.tensor([labels[fit[i]['category']] for i in ix],device=device)
        synchronize(device);t=time.perf_counter();opt.zero_grad(set_to_none=True)
        raw=raw_forward(model,fit_cache.batch(ix,device));loss,ce,sc,logits=objective(raw,head,y,kind)
        if not torch.isfinite(loss):raise ValueError('Nonfinite objective')
        loss.backward();params=list(model.parameters())+(list(head.parameters()) if kind!='supcon' else [])
        norm=torch.nn.utils.clip_grad_norm_(params,1.)
        if not torch.isfinite(norm):raise ValueError('Nonfinite gradients')
        opt.step();synchronize(device);optimization_seconds+=time.perf_counter()-t
        history.append({'step':step,'loss':float(loss.detach().cpu()),'ce':float(ce.detach().cpu()),
            'supcon':float(sc.detach().cpu()),'gradient_norm':float(norm.cpu()),
            'native_training_accuracy':float((logits.argmax(dim=1)==y).float().mean().detach().cpu()) if kind!='supcon' else None})
        if step%100==0:print(json.dumps({'task':task,'objective':kind,'seed':seed,'step':step,
            'rate':rate,'optimization_seconds':optimization_seconds,'loss':history[-1]['loss']}),flush=True)
        if step in checkpoints:
            checkpoint=path/f'step-{step}';checkpoint.mkdir()
            weight_hash=save_weights(model,checkpoint/'encoder.safetensors')
            x,xd=encode(model,fit_cache,device),encode(model,dev_cache,device)
            p,trials,acc=probe(x,[r['category'] for r in fit],xd,[r['category'] for r in selection],classes)
            p.update(encoder_sha256=weight_hash,step=step,task=task,objective=kind,seed=seed,rate=rate)
            write_new(checkpoint/'probe.json',p)
            native={'classes':classes,'coefficients':head.weight.detach().cpu().tolist(),
                'intercept':head.bias.detach().cpu().tolist(),'temperature':1.,'encoder_sha256':weight_hash}
            write_new(checkpoint/'native.json',native)
            # Preserve source-bound development decisions, not just a selection scalar.
            from .train_linear import probabilities
            dev_choices=probabilities(xd,p).argmax(axis=1)
            result={'step':step,'selection_accuracy':acc,'trials':trials,'encoder_sha256':weight_hash,
                'probe_sha256':digest(p),'native_sha256':digest(native),
                'selection_predictions':[{'id':r['id'],'text_sha256':digest(r['text']),'gold':r['category'],
                    'choice':classes[int(i)]} for r,i in zip(selection,dev_choices)]}
            write_new(checkpoint/'selection.json',result);saved.append(result)
            print(json.dumps({'checkpoint':str(checkpoint),'selection_accuracy':acc}),flush=True)
            model.train();del x,xd
    metadata={'task':task,'objective':kind,'seed':seed,'rate':rate,'checkpoints':saved,
        'optimization_seconds':optimization_seconds,'total_seconds':time.perf_counter()-started,
        'updates':max(checkpoints),'message_slots':max(checkpoints)*32,'history':history,
        'protocol_sha256':digest(PROTOCOL),'fit_rows_sha256':digest(fit),'selection_rows_sha256':digest(selection),
        'base_model_sha256':digest(old),'implementation_sha256':implementation_digest()}
    write_new(path/'trajectory.json',metadata)
    del opt,model,head;gc.collect()
    if device=='mps':torch.mps.empty_cache()
    return metadata


def prepare_task(old,task,path,device):
    import numpy as np
    fit=partition(PROTOCOL['data_root'],task,'fit');dev=partition(PROTOCOL['data_root'],task,'selection')
    classes=sorted({r['category'] for r in fit});path.mkdir()
    model=load(old,device)
    x=encode(model,Cache(model,task,fit),device);xd=encode(model,Cache(model,task,dev),device)
    warm=warm_head(x,[r['category'] for r in fit],classes)
    p,trials,acc=probe(x,[r['category'] for r in fit],xd,[r['category'] for r in dev],classes)
    write_new(path/'warm-head.json',warm);write_new(path/'frozen-probe.json',p)
    write_new(path/'frozen-selection.json',{'selection_accuracy':acc,'trials':trials})
    np.savez_compressed(path/'frozen-features.npz',fit=x,selection=xd)
    del model;gc.collect()
    return fit,dev,classes,warm


def main():
    import importlib.metadata
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output-dir',required=True);parser.add_argument('--device',default='mps',choices=['cpu','mps','cuda'])
    args=parser.parse_args();root=Path(args.output_dir);root.mkdir(parents=True,exist_ok=False)
    old=base_artifact()
    record=dict(PROTOCOL,brief_sha256=hashlib.sha256(Path(PROTOCOL['brief']).read_bytes()).hexdigest(),
                data_manifest_sha256=digest(json.loads((Path(PROTOCOL['data_root'])/'manifest.json').read_text())),
                implementation_sha256=implementation_digest(),base_model_sha256=digest(old))
    if record!=json.loads(Path('benchmarks/models/adequacy-v1-protocol.json').read_text()):
        raise ValueError('Implementation or protocol differs from committed freeze')
    write_new(root/'protocol.json',record)
    all_choices={}
    for task in PROTOCOL['tasks']:
        task_path=root/task;fit,dev,classes,warm=prepare_task(old,task,task_path,args.device)
        write_new(task_path/'smoke.json',smoke(old,task,fit,warm,args.device))
        choices={}
        # Equal selection opportunity per objective, separate screen seed.
        for kind in PROTOCOL['objectives']:
            scores=[]
            for rate in PROTOCOL['screen_rates']:
                r=trajectory(old,task,fit,dev,classes,warm,kind,7,rate,[400],
                    task_path/f'screen-{kind}-{rate}',args.device)
                scores.append({'rate':rate,'selection_accuracy':r['checkpoints'][0]['selection_accuracy']})
            chosen=max(scores,key=lambda r:(r['selection_accuracy'],-r['rate']))
            choices[kind]={'rate':chosen['rate'],'screen':scores}
        write_new(task_path/'screen-choices.json',choices)
        # Rotate objective order by seed rather than always running one objective first.
        for seed_index,seed in enumerate(PROTOCOL['seeds']):
            order=PROTOCOL['objectives'][seed_index:]+PROTOCOL['objectives'][:seed_index]
            for kind in order:
                trajectory(old,task,fit,dev,classes,warm,kind,seed,choices[kind]['rate'],PROTOCOL['checkpoints'],
                    task_path/f'{kind}-{seed}',args.device)
        for kind in PROTOCOL['objectives']:
            means=[]
            for step in PROTOCOL['checkpoints']:
                values=[json.loads((task_path/f'{kind}-{seed}'/f'step-{step}'/'selection.json').read_text())['selection_accuracy']
                        for seed in PROTOCOL['seeds']]
                means.append({'step':step,'mean_selection_accuracy':sum(values)/len(values)})
            chosen=max(means,key=lambda r:(r['mean_selection_accuracy'],-r['step']))
            choices[kind].update(selected_step=chosen['step'],mean_selection_accuracy=chosen['mean_selection_accuracy'],curve=means)
        write_new(task_path/'final-choices.json',choices);all_choices[task]=choices
    challenger=max(['ce','hybrid'],key=lambda kind:(all_choices['banking77'][kind]['mean_selection_accuracy'],kind=='ce'))
    write_new(root/'choices-sealed.json',{'tasks':all_choices,'challenger':challenger,'protocol_sha256':digest(record),
        'base_model_sha256':digest(old),'platform':platform.platform(),'device':args.device,
        'packages':{name:importlib.metadata.version(name) for name in ['torch','numpy','sentence-transformers','transformers','scikit-learn']},
        'calibration_opened':False,'lockboxes_opened':False})
    print(json.dumps({'all_choices_frozen':True,'challenger':challenger,'choices':all_choices}),flush=True)


if __name__=='__main__':main()
