"""Export a reviewed request-level seed. No labels are inferred or modified."""
import argparse
from collections import defaultdict
import hashlib
import json
from pathlib import Path

def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def read(p):return json.loads(Path(p).read_text())

def export(data_path,qualification_path,audit_path,output):
    data=read(data_path);review=read(qualification_path);audit=read(audit_path);digest=sha(data_path)
    if review.get('status')!='qualified_source_grounded_seed_not_training_clearance' or review.get('data_sha256')!=digest:
        raise ValueError('Exact independent data qualification required')
    if audit.get('status')!='mechanical_checks_passed' or audit.get('data_sha256')!=digest:
        raise ValueError('Matching mechanical audit required')
    groups=defaultdict(list)
    for c in data['cases']:
        split=c['split']
        if split not in ('train','calibration','development','unknown_review','probe_review'):raise ValueError('Unknown partition')
        if split in ('train','calibration','development') and c['label_state']=='undetermined':raise ValueError('Unknown cannot enter supervised export')
        groups[split].append({'id':c['id'],
            'input':{'request':c['request'],'options':[{k:o[k]for k in ('id','text')}for o in c['options']]},
            'target':{'valid_option_ids':c['valid_option_ids'],'label_state':c['label_state']},
            'metadata':{**{k:v for k,v in c.items()if k not in ('id','request','options','valid_option_ids','label_state')},
                        'option_provenance':[{k:v for k,v in o.items()if k!='text'}for o in c['options']]}})
    output=Path(output);output.mkdir(parents=True,exist_ok=False)
    manifest={'source_data_sha256':digest,'qualification_sha256':sha(qualification_path),'mechanical_audit_sha256':sha(audit_path),'training_clearance':False,
              'model_input_fields':['input.request','input.options.id','input.options.text'],'target_fields':['target.valid_option_ids','target.label_state'],
              'never_use_as_model_input':['target','metadata'],'files':{}}
    for split,rows in sorted(groups.items()):
        p=output/(split+'.jsonl')
        with p.open('x')as f:
            for row in rows:f.write(json.dumps(row,ensure_ascii=False,separators=(',',':'))+'\n')
        manifest['files'][p.name]={'cases':len(rows),'sha256':sha(p),'use':'fitting seed' if split=='train' else 'never fit on this partition'}
    (output/'manifest.json').write_text(json.dumps(manifest,indent=2)+'\n')
    return manifest

if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    for k in ['data','qualification','audit','output']:p.add_argument('--'+k,required=True)
    a=p.parse_args();print(json.dumps(export(a.data,a.qualification,a.audit,a.output),indent=2))
