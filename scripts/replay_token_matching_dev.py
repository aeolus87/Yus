"""Independent saved-checkpoint replay of every development decision."""
import gc
import json
from pathlib import Path

import numpy as np
import torch
from sentence_transformers import SentenceTransformer

from yus.benchmark import digest,write_new
from yus.compression import data
from yus.token_matching import evaluate


def main():
    root=Path('benchmarks/runs/token-matching-v1')
    summary=json.loads((root/'summary.json').read_text())
    if (root/'dev-replay.json').exists():raise FileExistsError('Development replay already exists')
    old=json.loads(Path('benchmarks/models/banking77-linear-v1.json').read_text())
    _,dev,_=data(old)
    assert digest(dev)==summary['dev_rows_sha256']
    replay=[]
    for item in summary['runs']:
        run=root/f"{item['arm']}-{item['seed']}"
        model=SentenceTransformer(str(run/'encoder'),device=summary['device'],trust_remote_code=False).float().eval()
        head=json.loads((run/'head.json').read_text());r=json.loads((run/'result.json').read_text())
        with np.load(run/'prototypes.npz',allow_pickle=False) as saved:
            refs=(torch.tensor(saved['tokens'],device=summary['device']),torch.tensor(saved['mask'],device=summary['device']))
        _,choices,_=evaluate(model,head,old,dev,refs,summary['device'])
        predictions={}
        for scorer,ix in choices.items():
            preds=[{'id':f'original-dev-{i:04d}','text_sha256':digest(row['text']),'gold':row['category'],
                    'choice':head['classes'][int(j)]} for i,(row,j) in enumerate(zip(dev,ix))]
            assert sum(p['gold']==p['choice'] for p in preds)==r['scorers'][scorer]['dev_correct']
            predictions[scorer]=preds
        replay.append(dict(item,predictions=predictions))
        print('Verified',run.name,flush=True)
        del model,refs;gc.collect()
        if summary['device']=='mps':torch.mps.empty_cache()
    write_new(root/'dev-replay.json',{'dev_rows_sha256':digest(dev),'runs':replay})


if __name__=='__main__':main()
