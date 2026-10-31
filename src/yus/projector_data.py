"""Pinned synthetic Bitext open-set task; preserves failed MASSIVE preflight."""
import csv
import hashlib
import io
import json
from collections import Counter,defaultdict
from pathlib import Path
from .adequacy_data import canonical
from .benchmark import digest,write_new
ROOT=Path('benchmarks/runs/projector-v1')
SOURCE=Path('benchmarks/runs/projector-v1-source')
SOURCE_SHA='6f81102b0100b97b8468eb04368033a23206bf1fde9d53500d5806ec1001a434'

def read(p):return json.loads(Path(p).read_text())
def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def history():
    files=list(Path('benchmarks/runs/adequacy-v1-data').glob('*/*.json'))+list(Path('benchmarks/runs/hybrid-confirmation-v1/data').glob('*.json'))
    files += [Path('benchmarks/runs/hybrid-rejection-v1/rows.json'),Path('benchmarks/challenges/reliability-v1.json')];texts=set()
    def visit(x):
        if isinstance(x,dict):
            if isinstance(x.get('text'),str):texts.add(canonical(x['text']))
            for v in x.values():visit(v)
        elif isinstance(x,list):
            for v in x:visit(v)
    for p in files:visit(read(p))
    p=SOURCE/'historical-banking-test.csv'
    if sha(p)!='d12d6e3bc4c3103966ae786dc435913c0c563dfa328f5a3646d0e62cfeeb474d':raise ValueError('Historical source differs')
    for r in csv.DictReader(io.StringIO(p.read_text())):texts.add(canonical(r['text']))
    return texts,{str(p):sha(p) for p in sorted(files+[p])}

def prepare():
    out=ROOT/'data';out.mkdir(parents=True,exist_ok=False)
    if sha(SOURCE/'bitext.csv')!=SOURCE_SHA:raise ValueError('Source changed')
    raw=list(csv.DictReader(io.StringIO((SOURCE/'bitext.csv').read_text(encoding='utf-8-sig'))));labels=sorted({r['intent'] for r in raw})
    if len(raw)!=26872 or len(labels)!=27:raise ValueError('Schema differs')
    held=sorted(labels,key=lambda c:hashlib.sha256(('yus-projector-v1|intent|'+c).encode()).hexdigest())[:7];known=sorted(set(labels)-set(held))
    original=[{'id':f'bitext-{i:05d}','text':r['instruction'],'category':r['intent']} for i,r in enumerate(raw)]
    lab=defaultdict(set)
    for r in original:lab[canonical(r['text'])].add(r['category'])
    bad={t for t,v in lab.items() if len(v)>1};hist,bindings=history();excluded=[];parts={k:[] for k in ['fit','selection','calibration','test_id','test_ood']};unused=0
    for r in original:
        text=canonical(r['text']);reason='historical exact match' if text in hist else 'canonical conflicting labels' if text in bad else None
        if reason:excluded.append({'id':r['id'],'reason':reason,'text_sha256':digest(r['text'])});continue
        f=int(hashlib.sha256(('yus-projector-v1|split|'+text).encode()).hexdigest()[:16],16)/2**64
        name='fit' if f<.6 else 'selection' if f<.7 else 'calibration' if f<.8 else 'test'
        if r['category'] in held:
            if name=='test':parts['test_ood'].append(r)
            else:unused+=1
        else:parts['test_id' if name=='test' else name].append(r)
    for name,rr in parts.items():
        wanted=set(held if name=='test_ood' else known)
        if {r['category'] for r in rr}!=wanted:raise ValueError('Coverage missing: '+name)
        if name=='fit' and min(Counter(r['category'] for r in rr).values())<2:raise ValueError('Insufficient class pairs')
        write_new(out/(name+'.json'),rr)
    for i,l in enumerate(parts):
        for r in list(parts)[i+1:]:
            if {canonical(x['text']) for x in parts[l]}&{canonical(x['text']) for x in parts[r]}:raise ValueError('Group overlap')
    # Text-only nearest similarity audit; no model predictions. Flag, do not repair.
    import numpy as np
    from sklearn.feature_extraction.text import TfidfVectorizer
    from threadpoolctl import threadpool_limits
    texts=[r['text'] for rr in parts.values() for r in rr]
    v=TfidfVectorizer(analyzer='char',ngram_range=(3,3),binary=True,use_idf=False,norm='l2').fit(texts)
    reference=parts['fit']+parts['selection']+parts['calibration'];ref=v.transform([r['text'] for r in reference]);audit={}
    with threadpool_limits(limits=1):
        for name in ['test_id','test_ood']:
            query=v.transform([r['text'] for r in parts[name]]);flag=[]
            for start in range(0,len(parts[name]),128):
                sim=(query[start:start+128]@ref.T).toarray();ix=sim.argmax(axis=1);val=sim[np.arange(len(ix)),ix]
                flag.extend({'id':parts[name][start+k]['id'],'nearest_id':reference[int(i)]['id'],'similarity':float(s)} for k,(i,s) in enumerate(zip(ix,val)) if s>=.95)
            audit[name]={'cutoff':.95,'flagged':flag}
    m={'source':{'url':'https://huggingface.co/datasets/bitext/Bitext-customer-support-llm-chatbot-training-dataset/resolve/430d1a89bd93bd1fa23c16f29dd53e73f0087443/Bitext_Sample_Customer_Support_Training_Dataset_27K_responses-v11.csv','sha256':SOURCE_SHA,'license':'CDLA-Sharing-1.0, Bitext','card_sha256':sha(SOURCE/'bitext-README.md')},
       'scope':'Synthetic expert-curated customer support; unknown latent template overlap, not natural-user confirmation',
       'known_classes':known,'unknown_classes':held,'historical_file_bindings':bindings,'historical_canonical_n':len(hist),
       'excluded':excluded,'conflicting_groups':len(bad),'unused_unknown_rows':unused,'near_duplicate_audit':audit,
       'splits':{k:{'n':len(rr),'sha256':digest(rr),'class_counts':dict(Counter(r['category'] for r in rr)),
          'members':[{'id':r['id'],'text_sha256':digest(r['text']),'group_sha256':digest(canonical(r['text'])),'label_sha256':digest(r['category'])} for r in rr]} for k,rr in parts.items()}}
    write_new(ROOT/'manifest.json',m)
    public=Path('benchmarks/projector-v1-data-manifest.json')
    if public.exists():
        if read(public)!=m:raise ValueError('Existing committed manifest differs from reconstructed source')
    else:write_new(public,m)
    print(json.dumps({'counts':{k:len(v) for k,v in parts.items()},'held':held,'near_flags':{k:len(v['flagged']) for k,v in audit.items()}}))

def partition(name):
    m=read(ROOT/'manifest.json')
    if m!=read('benchmarks/projector-v1-data-manifest.json'):raise ValueError('Manifest differs')
    rr=read(ROOT/'data'/(name+'.json'))
    if digest(rr)!=m['splits'][name]['sha256']:raise ValueError('Partition differs')
    return rr
if __name__=='__main__':prepare()
