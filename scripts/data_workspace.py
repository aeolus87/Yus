#!/usr/bin/env python3
"""Model-free source/label workspace. Never trains or imports ML runtimes."""
import argparse
from collections import Counter, defaultdict
import hashlib
import importlib.metadata
import json
from pathlib import Path
import platform
import subprocess
import sys
import unicodedata

ROOT=Path(__file__).resolve().parents[1]
def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def canonical(s):return ' '.join(unicodedata.normalize('NFKC',s).casefold().split())
def load(p):return json.loads(Path(p).read_text())
def save(p,d):
    p=Path(p);p.parent.mkdir(parents=True,exist_ok=True)
    with p.open('x')as f:json.dump(d,f,indent=2);f.write('\n')

def doctor():
    versions={}
    for name,args in [('uv',['uv','--version']),('node',['node','--version']),('go',['go','version']),('rust',['rustc','--version'])]:
        try:versions[name]=subprocess.check_output(args,text=True,stderr=subprocess.STDOUT,timeout=10).strip()
        except (OSError,subprocess.SubprocessError):versions[name]='unavailable'
    packages=sorted((d.metadata['Name'],d.version)for d in importlib.metadata.distributions())
    return {'scope':'data preparation and review only','python':platform.python_version(),'machine':platform.machine(),'system':platform.system(),
            'runtime_versions':versions,'installed_python_packages':packages,'ml_runtime_imported':any(n in sys.modules for n in ['torch','transformers','sentence_transformers']),
            'network_needed_for_audit':False,'training_enabled':False,'secret_environment_variables_collected':False}

def audit(cases):
    """Check mechanical integrity, never substitute for semantic adjudication."""
    errors=[];ids=set();requests={};groups=defaultdict(set);operations=defaultdict(set);strata=defaultdict(Counter);unknown=[]
    for c in cases:
        cid=c['id'];split=c['split'];state=c['label_state'];opts=c['options'];valid=c['valid_option_ids']
        if cid in ids:errors.append({'id':cid,'code':'duplicate_id'})
        ids.add(cid)
        if split not in ('train','calibration','development','unknown_review','probe_review'):errors.append({'id':cid,'code':'invalid_split'})
        req=canonical(c['request'])
        if req in requests:errors.append({'id':cid,'code':'duplicate_request','other':requests[req]})
        requests[req]=cid
        if not 2<=len(opts)<=8 or len({o['id']for o in opts})!=len(opts) or len({canonical(o['text'])for o in opts})!=len(opts):errors.append({'id':cid,'code':'invalid_complete_menu'})
        if not set(valid)<={o['id']for o in opts} or len(set(valid))!=len(valid):errors.append({'id':cid,'code':'invalid_valid_set'})
        if state not in ('supported','known_none','undetermined'):errors.append({'id':cid,'code':'invalid_label_state'})
        if state=='supported' and not valid or state=='known_none' and valid:errors.append({'id':cid,'code':'label_state_conflict'})
        if state=='undetermined':
            unknown.append(cid)
            if split not in ('unknown_review','probe_review'):errors.append({'id':cid,'code':'unknown_in_supervised_split'})
        if state!='undetermined' and split=='unknown_review':errors.append({'id':cid,'code':'resolved_label_in_unknown_split'})
        if not c.get('component'):errors.append({'id':cid,'code':'missing_source_component'})
        elif split not in ('unknown_review','probe_review'):groups[c['component']].add(split)
        for o in opts:
            if len(o['text'])>2048 or not o['text'].strip():errors.append({'id':cid,'code':'invalid_tool_text'})
            if not o.get('source_refs') or not o.get('operation'):errors.append({'id':cid,'code':'missing_tool_provenance'})
            if split not in ('unknown_review','probe_review'):operations[o.get('operation','')].add(split)
        if len(c['request'])>2048 or not c['request'].strip():errors.append({'id':cid,'code':'invalid_request'})
        if not c.get('category'):errors.append({'id':cid,'code':'missing_category'})
        if not c.get('review_evidence'):errors.append({'id':cid,'code':'missing_semantic_review_evidence'})
        strata[split][state]+=1
    for component,splits in groups.items():
        if len(splits)>1:errors.append({'code':'source_component_crosses_split','component':component,'splits':sorted(splits)})
    for operation,splits in operations.items():
        if len(splits)>1:errors.append({'code':'operation_crosses_split','operation':operation,'splits':sorted(splits)})
    return {'status':'mechanical_checks_passed' if not errors else 'blocked','cases':len(cases),'split_counts':dict(strata),'unknown_ids':unknown,'errors':errors,
            'limits':['Mechanical checks cannot prove semantic truth, group completeness or generalization','Independent label/source review and exact source hashes required','No tokenizer budget qualification or training clearance follows'],
            'training_ready':False,'model_imported':False}

def main():
    p=argparse.ArgumentParser(description=__doc__);sub=p.add_subparsers(dest='command',required=True)
    d=sub.add_parser('doctor');d.add_argument('--output')
    a=sub.add_parser('audit');a.add_argument('--data',required=True);a.add_argument('--output',required=True)
    args=p.parse_args()
    if args.command=='doctor':
        result=doctor()
        if args.output:save(args.output,result)
    else:
        data=load(args.data);result=audit(data['cases']);result['data_sha256']=sha(args.data);save(args.output,result)
    print(json.dumps(result,indent=2))
    if result.get('status')=='blocked':raise SystemExit(1)
if __name__=='__main__':main()
