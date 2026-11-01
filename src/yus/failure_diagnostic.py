"""No-training 2x2 prefix/weight diagnostic. Reads only saved visible split jobs."""
import argparse
from collections import Counter
import hashlib
import json
import math
from pathlib import Path

from .experiment_worker import Encoder,file_sha256,validate_cases
from .experiment_pipeline import metrics,threshold,canonical

SPLIT_JOBS={'train':'train.job.json','calibration':'calibration-baseline.job.json','development':'development-baseline.job.json'}


def stats(values):
    if not values:return None
    ordered=sorted(values);n=len(ordered)
    def q(p):
        x=(n-1)*p;i=int(x);return ordered[i]+(ordered[min(i+1,n-1)]-ordered[i])*(x-i)
    mean=sum(values)/n
    return {'n':n,'mean':mean,'std':math.sqrt(sum((v-mean)**2 for v in values)/n),'min':ordered[0],'p05':q(.05),'median':q(.5),'p95':q(.95),'max':ordered[-1]}


def score_analysis(cases,rows,cut):
    by={r['id']:r['scores'] for r in rows};positive=[];negative=[];margins=[];supported_tops=[];none_tops=[]
    for c in cases:
        scores=by[c['id']];valid=set(c['valid_option_ids']);yes=[v for k,v in scores.items() if k in valid];no=[v for k,v in scores.items() if k not in valid]
        positive+=yes;negative+=no
        if yes and no:margins.append(max(yes)-max(no))
        (supported_tops if valid else none_tops).append(max(scores.values()))
    return {'metrics':metrics(cases,rows,cut),'valid_pair_scores':stats(positive),'invalid_pair_scores':stats(negative),'best_valid_minus_invalid_margin':stats(margins),'supported_top':stats(supported_tops),'none_top':stats(none_tops)}


def role_geometry(torch,vectors):
    x=torch.cat(vectors).float();centroid=x.mean(0);n=len(x)
    mean_dot=float(((x.sum(0).square().sum()-x.square().sum())/(n*(n-1))).cpu()) if n>1 else None
    return {'vectors':n,'centroid_norm':float(centroid.norm().cpu()),'mean_off_diagonal_cosine':mean_dot},centroid


def run(run_dir,output,device='mps'):
    import torch
    run_dir=Path(run_dir);output=Path(output);output.mkdir(parents=True,exist_ok=False)
    parts={name:json.loads((run_dir/job).read_text())['cases'] for name,job in SPLIT_JOBS.items()}
    for cases in parts.values():validate_cases(cases)
    binding=json.loads((run_dir/'candidate-binding.json').read_text())
    for name,expected in binding['files'].items():
        if file_sha256(name)!=expected:raise ValueError('Candidate checkpoint binding changed')
    train_meta=json.loads((run_dir/'train.json').read_text());scale=train_meta['learned_scale'];bias=train_meta['learned_bias']
    arms={};raw_outputs={};deltas={}
    for weights in ['original','trained']:
        enc=Encoder(device,run_dir/'train-artifacts' if weights=='trained' else None);enc.model.eval()
        if weights=='original':
            original={name:p.detach().cpu().clone() for name,p in enc.model.named_parameters()}
        else:
            by_layer={}
            for name,p in enc.model.named_parameters():
                before=original[name];difference=p.detach().cpu()-before
                group='embeddings' if '.embeddings.' in name else 'layer.'+name.split('.encoder.layer.')[1].split('.')[0] if '.encoder.layer.' in name else 'other'
                entry=by_layer.setdefault(group,{'squared_update':0.,'squared_initial':0.,'elements':0})
                entry['squared_update']+=float(difference.double().square().sum());entry['squared_initial']+=float(before.double().square().sum());entry['elements']+=p.numel()
            deltas={name:{**v,'relative_l2_update':math.sqrt(v['squared_update']/v['squared_initial']) if v['squared_initial'] else None} for name,v in by_layer.items()}
        for prefixed in [False,True]:
            name=weights+('_prefixed' if prefixed else '_raw');enc.prefixed=prefixed;enc.cache.clear();split_rows={};geometries={}
            with torch.inference_mode():
                for split,cases in parts.items():
                    rows=[];queries=[];actions={}
                    for c in cases:
                        enc.prepare(c['options']);q=enc.vectors([c['request']],'request');queries.append(q.detach().cpu())
                        a=torch.cat([enc.cache[o['text']] for o in c['options']])
                        raw=(q@a.T).flatten();logits=scale*raw+bias
                        raw_values=raw.detach().cpu().tolist();values=logits.detach().cpu().tolist()
                        rows.append({'id':c['id'],'scores':{o['id']:float(v) for o,v in zip(c['options'],values,strict=True)},'cosines':{o['id']:float(v) for o,v in zip(c['options'],raw_values,strict=True)}})
                        for o in c['options']:actions[o['text']]=enc.cache[o['text']].detach().cpu()
                    split_rows[split]=rows
                    qg,qc=role_geometry(torch,queries);ag,ac=role_geometry(torch,list(actions.values()))
                    geometries[split]={'queries':qg,'unique_actions':ag,'centroid_cross_role_cosine':float(torch.nn.functional.cosine_similarity(qc[None],ac[None]).item()),'mean_cross_role_cosine':float((qc@ac).item())}
            cut=threshold(parts['calibration'],split_rows['calibration']);arm={'cut':cut,'weights':weights,'prefixed':prefixed,'scale':scale,'bias':bias,'splits':{},'role_geometry':geometries}
            for split,cases in parts.items():
                arm['splits'][split]=score_analysis(cases,split_rows[split],cut)
                source_groups={}
                job=json.loads((run_dir/SPLIT_JOBS[split]).read_text())
                # Runtime jobs intentionally omit provenance; stratify by construction IDs only later.
                arm['splits'][split]['raw_cosine_analysis']=score_analysis(cases,[{'id':r['id'],'scores':r['cosines']} for r in split_rows[split]],(cut-bias)/scale)
            arms[name]=arm;raw_outputs[name]=split_rows
            print(name,{s:a['metrics'] for s,a in arm['splits'].items()},flush=True)
        del enc
        if device=='mps':torch.mps.empty_cache()
    # Match historical score heads separately from the common factorial head.
    replay={}
    for arm,backend in [('original_raw','baseline'),('trained_prefixed','candidate')]:
        comparisons={}
        for split in ['calibration','development']:
            saved=json.loads((run_dir/f'{split}-{backend}.worker.json').read_text())['scores'];by={r['id']:r for r in raw_outputs[arm][split]}
            errors=[abs(v-by[r['id']]['cosines' if backend=='baseline' else 'scores'][key]) for r in saved for key,v in r['scores'].items()]
            comparisons[split]={'max_abs_error':max(errors),'within_mps_tolerance':max(errors)<=1e-4}
        replay[arm]=comparisons
    result={'type':'diagnostic_not_new_confirmation','score_policy':'Same fixed trained scale/bias for all four cells; raw cosines retained separately.','inputs_sha256':{job:file_sha256(run_dir/job) for job in SPLIT_JOBS.values()},'checkpoint_binding_sha256':file_sha256(run_dir/'candidate-binding.json'),'arms':arms,'historical_replay':replay,'weight_updates':deltas,'training_steps':train_meta['steps'],'training_loss':{'first_10':stats(train_meta['losses'][:10]),'last_10':stats(train_meta['losses'][-10:])},'protected_confirmation_opened':False,'research_evaluation_scored':False}
    (output/'factorial.json').write_text(json.dumps(result,indent=2,allow_nan=False)+'\n');(output/'scores.json').write_text(json.dumps(raw_outputs,indent=2,allow_nan=False)+'\n')
    if not all(c['within_mps_tolerance'] for a in replay.values() for c in a.values()):raise ValueError('Historical replay mismatch; do not interpret factorial until verified')
    return result


def main():
    parser=argparse.ArgumentParser();parser.add_argument('--run',required=True);parser.add_argument('--output',required=True);parser.add_argument('--device',default='mps',choices=['mps','cpu']);args=parser.parse_args();run(args.run,args.output,args.device)

if __name__=='__main__':main()
