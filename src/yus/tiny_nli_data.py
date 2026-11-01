"""Prescore opaque packet and exact token audit; never loads model weights."""
import json
import random
from pathlib import Path

from .benchmark import digest, write_new
from .adequacy_data import canonical
from .runtime import normalize_options
from .nli_runtime import SNAPSHOT, hypothesis

ROOT=Path('benchmarks/runs/tiny-nli-v1')
DATA={
 'development':Path('benchmarks/challenges/runtime-options-v1-development.json'),
 'regression':Path('benchmarks/challenges/runtime-options-v1-acceptance.json'),
 'confirmation':Path('benchmarks/challenges/tiny-nli-v1-confirmation.json'),
}

def packet():
    seen=set();data={k:json.loads(p.read_text()) for k,p in DATA.items()}
    for part,d in data.items():
        want={'development':(40,20),'regression':(100,20),'confirmation':(300,100)}[part]
        assert (len(d['cases']),sum(c['gold'] is None for c in d['cases']))==want
        assert len({c['id'] for c in d['cases']})==want[0]
        for c in d['cases']:
            options=normalize_options(c['options'])
            assert c['gold'] is None or c['gold'] in {o.id for o in options}
            key=canonical(c['request']);assert key and key not in seen;seen.add(key)
    cases=list(data['confirmation']['cases']);random.Random(913406).shuffle(cases)
    opaque=[];mapping=[]
    for i,c in enumerate(cases):
        key=digest({'i':i,'request':c['request']})[:24]
        ids={o['id']:f'option-{j+1}' for j,o in enumerate(c['options'])}
        opaque.append({'opaque_id':key,'request':c['request'],'options':[{'id':ids[o['id']],'text':o['text']} for o in c['options']]})
        mapping.append({'opaque_id':key,'id':c['id'],'option_ids':ids,'expected':None if c['gold'] is None else ids[c['gold']]})
    write_new(ROOT/'blind-cases.json',opaque);write_new(ROOT/'blind-mapping.json',mapping)

def audit():
    from transformers import AutoTokenizer
    t=AutoTokenizer.from_pretrained(SNAPSHOT,local_files_only=True)
    rows={};maximum={'request':0,'option':0,'pair':0}
    for part,p in DATA.items():
        rows[part]=[]
        for c in json.loads(p.read_text())['cases']:
            raw=t([c['request']]+[o['text'] for o in c['options']],truncation=False)['input_ids']
            pairs=t([c['request']]*len(c['options']),[hypothesis(o['text']) for o in c['options']],truncation=False)['input_ids']
            lengths=list(map(len,raw));pair_lengths=list(map(len,pairs))
            assert lengths[0]<=128 and max(lengths[1:])<=48 and max(pair_lengths)<=512
            maximum['request']=max(maximum['request'],lengths[0]);maximum['option']=max(maximum['option'],*lengths[1:]);maximum['pair']=max(maximum['pair'],*pair_lengths)
            rows[part].append({'id':c['id'],'raw_lengths':lengths,'pair_lengths':pair_lengths,'raw_tokens_sha256':digest(raw),'pair_tokens_sha256':digest(pairs)})
    write_new(ROOT/'candidate-token-audit.json',{'rows':rows,'maximum':maximum,'truncation':False})

def baseline_audit():
    from transformers import AutoTokenizer
    from .runtime import REVISION
    snapshot=Path.home()/'.cache/huggingface/hub/models--sentence-transformers--all-MiniLM-L6-v2/snapshots'/REVISION
    t=AutoTokenizer.from_pretrained(snapshot,local_files_only=True)
    rows={};maximum=[0,0]
    for part,p in DATA.items():
        rows[part]=[]
        for c in json.loads(p.read_text())['cases']:
            ids=t([c['request']]+[o['text'] for o in c['options']],truncation=False)['input_ids'];ns=list(map(len,ids))
            assert ns[0]<=128 and max(ns[1:])<=48
            maximum=[max(maximum[0],ns[0]),max(maximum[1],*ns[1:])]
            rows[part].append({'id':c['id'],'lengths':ns,'token_ids_sha256':digest(ids)})
    write_new(ROOT/'baseline-token-audit.json',{'rows':rows,'maximum':maximum,'truncation':False})

if __name__=='__main__':
    import sys
    {'packet':packet,'audit':audit,'baseline-audit':baseline_audit}[sys.argv[1]]()
