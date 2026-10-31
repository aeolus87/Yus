"""Matched supported-input comparison, not a general model leaderboard."""
import importlib.metadata
import json
import time
from pathlib import Path

from yus.benchmark import digest, percentile, write_new
from yus.challenge import synchronize

MODEL='convaiinnovations/laya'
REVISION='7b928d828b7b0e022f929d9bd2e44165aa270148'
CODE='118d361a774c9a28cd02a78d6cf4d2af0614f422'


def main():
    import laya
    from laya.common import build_head
    data=json.loads(Path('benchmarks/challenges/reliability-v1.json').read_text())
    frozen=json.loads(Path('benchmarks/challenges/reliability-v1-freeze.json').read_text())
    if digest(data)!=frozen['dataset_sha256']:raise ValueError('Frozen dataset mismatch')
    output=Path('benchmarks/results/reliability-v1-laya-english.json')
    if output.exists():raise FileExistsError(output)
    classes=data['classes']
    # Numeric IDs avoid repeating the semantic label twice in Laya's key:description rendering.
    criteria={str(i):label.replace('_',' ') for i,label in enumerate(classes)}
    instruction='Choose the banking support intent that best describes this customer request.'
    questions={'intent':{'type':'choice','instructions':instruction,'criteria':criteria}}
    started=time.perf_counter()
    agent=laya.load(MODEL,revision=REVISION,device='mps')
    head,markers,stats=build_head(agent.tok,{'t':'choice','ins':instruction,'crit':criteria},head_max_len=1024)
    if len(markers)!=77 or stats['options_distinct']!=77 or stats['tokens_per_option'] is not None:
        raise ValueError('Laya candidate truncation; comparison would be invalid')
    cases=[c for c in data['cases'] if c['gold'] is not None]
    kwargs={'head_max_len':1024,'max_len':2048}
    agent.system_one(cases[0]['text'],questions,**kwargs);synchronize('mps')
    setup=time.perf_counter()-started
    predictions=[]
    for i,c in enumerate(cases):
        synchronize('mps');t0=time.perf_counter()
        try:
            response=agent.system_one(c['text'],questions,**kwargs);synchronize('mps')
            answer=response['answers']['intent'];key=str(answer['choice'])
            row={'id':c['id'],'choice':classes[int(key)],'native_answer':answer,'usage':response.get('usage')}
        except Exception as exc:row={'id':c['id'],'error':type(exc).__name__+': '+str(exc)[:300]}
        row['latency_ms']=(time.perf_counter()-t0)*1000;predictions.append(row)
        if (i+1)%25==0:print(f'{i+1}/{len(cases)}',flush=True)
    by_id={p['id']:p for p in predictions};slices={}
    for name in sorted({c['slice'] for c in cases}):
        group=[c for c in cases if c['slice']==name];correct=sum(by_id[c['id']].get('choice')==c['gold'] for c in group)
        slices[name]={'n':len(group),'correct':correct,'accuracy':correct/len(group),'errors':sum('error'in by_id[c['id']] for c in group)}
    result={'dataset_sha256':digest(data),'model':MODEL,'revision':REVISION,'code_revision':CODE,
            'package_version':importlib.metadata.version('laya'),'config':kwargs,'head_tokens':len(head),'candidate_stats':stats,
            'setup_seconds_including_download_if_needed':setup,'device':'mps','slices':slices,'predictions':predictions,
            'warm_latency':{'median_ms':percentile([p['latency_ms'] for p in predictions],.5),'p95_ms':percentile([p['latency_ms'] for p in predictions],.95)},
            'limitations':['Laya English general checkpoint versus a BANKING77-trained specialist; not a general leaderboard.',
                           'Expanded context budget keeps full candidate descriptions. Different architectures and token budgets.',
                           'OOD rejection excluded: forcing only 77 banking choices would not test Laya native rejection ability.',
                           'Challenge labels are provisional AI-authored labels, not independently human-reviewed.']}
    write_new(output,result);print(json.dumps({k:v for k,v in result.items() if k!='predictions'},indent=2))


if __name__=='__main__':main()
