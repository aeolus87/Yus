import hashlib
import json

import pytest

from yus.adequacy_selection_audit import checkpoint
from yus.benchmark import digest


def fixture(tmp_path):
    p=tmp_path/'step-200';p.mkdir();weight_hash=hashlib.sha256(b'weights').hexdigest()
    (p/'encoder.safetensors').write_bytes(b'weights')
    rows=[{'id':'one','text':'source one','category':'a'},{'id':'two','text':'source two','category':'a'}]
    head={'classes':['a','b'],'encoder_sha256':weight_hash,'selected_C':.1,
          'step':200,'task':'task','objective':'ce','seed':87,'rate':2e-5}
    native={'classes':['a','b'],'encoder_sha256':weight_hash}
    r={'step':200,'selection_accuracy':1.,'encoder_sha256':weight_hash,'probe_sha256':digest(head),'native_sha256':digest(native),
       'trials':[{'C':c,'converged':True,'selection_accuracy':1.} for c in [.1,1,10,100]],
       'selection_predictions':[{'id':row['id'],'text_sha256':digest(row['text']),'gold':'a','choice':'a'} for row in rows]}
    for name,value in [('probe',head),('native',native),('selection',r)]:(p/(name+'.json')).write_text(json.dumps(value))
    return p,rows,head,r


def test_selection_audit_enforces_probe_tie_rule_even_with_valid_hashes(tmp_path):
    p,rows,head,r=fixture(tmp_path)
    args=(tmp_path,'task','ce',87,2e-5,200,{'checkpoints':[r]},rows,['a','b'])
    assert checkpoint(*args)==1.
    head['selected_C']=1
    r['probe_sha256']=digest(head)
    (p/'probe.json').write_text(json.dumps(head));(p/'selection.json').write_text(json.dumps(r))
    with pytest.raises(ValueError,match='Probe selection rule'):
        checkpoint(*args)


def test_selection_audit_binds_labels_to_source_rows(tmp_path):
    p,rows,head,r=fixture(tmp_path)
    r['selection_predictions'][0]['gold']='b'
    (p/'selection.json').write_text(json.dumps(r))
    with pytest.raises(ValueError,match='source binding'):
        checkpoint(tmp_path,'task','ce',87,2e-5,200,{'checkpoints':[r]},rows,['a','b'])
