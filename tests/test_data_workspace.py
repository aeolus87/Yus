import importlib.util
from pathlib import Path

spec=importlib.util.spec_from_file_location('data_workspace',Path(__file__).parents[1]/'scripts/data_workspace.py')
module=importlib.util.module_from_spec(spec);spec.loader.exec_module(module)

def row(cid,split='train',state='supported',component='family-a'):
    return {'id':cid,'split':split,'label_state':state,'component':component,'request':'request '+cid,'category':'return_role',
            'options':[{'id':'a','text':'Return a position','operation':'test.index','source_refs':['source:a']},{'id':'b','text':'Return the value','operation':'test.value','source_refs':['source:b']}],
            'valid_option_ids':['a'] if state=='supported' else [],'review_evidence':['review-a:'+cid,'review-b:'+cid]}

def test_unknown_cannot_silently_enter_training():
    report=module.audit([row('a',state='undetermined')]);assert report['status']=='blocked'
    assert 'unknown_in_supervised_split' in {e['code']for e in report['errors']}

def test_shared_operation_and_component_cannot_cross_partitions():
    report=module.audit([row('a'),row('b',split='development')]);codes={e['code']for e in report['errors']}
    assert {'source_component_crosses_split','operation_crosses_split'}<=codes

def test_reviewed_unknown_is_preserved_and_never_clears_training():
    r=module.audit([row('a'),row('u',split='unknown_review',state='undetermined')])
    assert r['status']=='mechanical_checks_passed' and r['unknown_ids']==['u'] and r['training_ready'] is False

def test_missing_provenance_and_impossible_valid_set_fail():
    c=row('a');c['valid_option_ids']=['not-offered'];c['options'][0]['source_refs']=[]
    assert {'invalid_valid_set','missing_tool_provenance'}<={e['code']for e in module.audit([c])['errors']}

def test_uncertainty_probe_may_resolve_without_forcing_unknown():
    r=module.audit([row('probe',split='probe_review',state='known_none')])
    assert r['status']=='mechanical_checks_passed' and r['split_counts']['probe_review']['known_none']==1
