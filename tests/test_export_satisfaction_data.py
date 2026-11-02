import importlib.util
import json
from pathlib import Path
import pytest
spec=importlib.util.spec_from_file_location('export_data',Path(__file__).parents[1]/'scripts/export_satisfaction_data.py');m=importlib.util.module_from_spec(spec);spec.loader.exec_module(m)
def put(p,data):p.write_text(json.dumps(data));return p

def setup(tmp_path,unknown=False):
    data=put(tmp_path/'cases.json',{'cases':[{'id':'a','request':'Choose the position','options':[{'id':'tool','text':'Return a position','source_refs':['private_evidence']}],
        'split':'train','label_state':'undetermined' if unknown else 'supported','valid_option_ids':['tool'],'review_evidence':['label oracle']}]})
    q=put(tmp_path/'q.json',{'status':'qualified_source_grounded_seed_not_training_clearance','data_sha256':m.sha(data)})
    a=put(tmp_path/'a.json',{'status':'mechanical_checks_passed','data_sha256':m.sha(data)})
    return data,q,a

def test_changed_labels_invalidate_export(tmp_path):
    d,q,a=setup(tmp_path);d.write_text(d.read_text()+' ')
    with pytest.raises(ValueError):m.export(d,q,a,tmp_path/'out')
    assert not(tmp_path/'out').exists()

def test_unknown_refused_even_if_review_were_incorrect(tmp_path):
    d,q,a=setup(tmp_path,True)
    with pytest.raises(ValueError):m.export(d,q,a,tmp_path/'out')

def test_export_preserves_reviewed_rows_and_is_exclusive(tmp_path):
    d,q,a=setup(tmp_path);out=tmp_path/'out';manifest=m.export(d,q,a,out)
    row=json.loads((out/'train.jsonl').read_text())
    assert row['input']=={'request':'Choose the position','options':[{'id':'tool','text':'Return a position'}]}
    assert row['target']['valid_option_ids']==['tool'] and row['metadata']['review_evidence']==['label oracle']
    assert 'private_evidence' not in json.dumps(row['input']) and 'label oracle' not in json.dumps(row['input'])
    assert manifest['training_clearance'] is False
    with pytest.raises(FileExistsError):m.export(d,q,a,out)
