"""Export replayable role geometry for original, failed and conditioned encoders."""
import argparse
import json
from pathlib import Path

from .experiment_worker import Encoder,file_sha256
from .failure_diagnostic import role_geometry
from .corpus_v2 import encode,digest

ROOT=Path(__file__).resolve().parents[2]
RUN=ROOT/'benchmarks/runs/pipeline-v2/applicability-bce-01'
CONTROL=ROOT/'benchmarks/runs/investigation-v1/conditioning-01'


def run(output):
    import torch
    import numpy as np
    out=Path(output);out.mkdir(parents=True,exist_ok=False);arrays={};summary={}
    parts={s:json.loads((RUN/f).read_text())['cases'] for s,f in [('train','train.job.json'),('development','development-baseline.job.json')]}
    for name,checkpoint in [('original',None),('failed',RUN/'train-artifacts'),('conditioned',CONTROL/'train-artifacts')]:
        enc=Encoder('mps',checkpoint);enc.prefixed=True;enc.model.eval();summary[name]={}
        with torch.inference_mode():
            for split,cases in parts.items():
                queries=[];actions={}
                for c in cases:
                    enc.prepare(c['options']);queries.append(enc.vectors([c['request']],'request').detach().cpu())
                    for o in c['options']:actions[o['text']]=enc.cache[o['text']].detach().cpu()
                qg,qc=role_geometry(torch,queries);ag,ac=role_geometry(torch,list(actions.values()))
                summary[name][split]={'queries':qg,'unique_actions':ag,'centroid_cross_role_cosine':float(torch.nn.functional.cosine_similarity(qc[None],ac[None]).item()),'mean_cross_role_cosine':float((qc@ac).item())}
                arrays[name+'_'+split+'_queries']=torch.cat(queries).numpy();arrays[name+'_'+split+'_actions']=torch.cat(list(actions.values())).numpy()
        del enc;torch.mps.empty_cache()
    np.savez_compressed(out/'features.npz',**arrays)
    result={'scope':'Geometry only, original/failed/conditioned weights with same role prefixes; no evaluation cases.','geometry':summary,'features_sha256':file_sha256(out/'features.npz'),'code_sha256':digest(Path(__file__).read_bytes()),'conditioned_checkpoint_sha256':file_sha256(CONTROL/'train-artifacts/weights.safetensors'),'failed_checkpoint_sha256':file_sha256(RUN/'train-artifacts/weights.safetensors'),'protected_confirmation_opened':False,'research_evaluation_scored':False}
    (out/'geometry.json').write_bytes(encode(result));print(json.dumps(result,indent=2),flush=True);return result

if __name__=='__main__':
    parser=argparse.ArgumentParser();parser.add_argument('--output',required=True);args=parser.parse_args();run(args.output)
