from copy import deepcopy
import pytest
from yus.capability_contract import POLICY, validate_annotation, case_binding


def claim(status, evidence):
    return {'status':status,'evidence':evidence,'reason':'Literal description checked'}


def fixture():
    case={'id':'artificial-hourly','request':'Give hourly weather updates','options':[{'id':'current','text':'Get current weather data.'},{'id':'hourly','text':'Get hourly weather updates.'}]}
    annotation={'case_id':case['id'],'case_sha256':case_binding(case),'policy_id':POLICY,'intent_status':'clear','outcomes':[{'id':'weather','operation':'retrieve weather','constraints':[{'id':'hourly','requirement':'hourly updates'}]}],'judgments':[]}
    for o in case['options']:
        annotation['judgments'].append({'option_id':o['id'],'outcomes':[{'outcome_id':'weather','operation':claim('explicit',[o['text']]),'constraints':[{'constraint_id':'hourly',**claim('explicit' if o['id']=='hourly' else 'not_claimed',[o['text']] if o['id']=='hourly' else [])}]}]})
    return case,annotation


def test_matching_core_operation_cannot_erase_unclaimed_required_qualifier():
    c,a=fixture();r=validate_annotation(c,a)
    assert r['candidate_valid_option_ids']==['hourly'] and r['active_policy'] is False
    assert r['semantic_review_required'] is True


def test_omitting_qualifier_record_or_action_judgment_fails_closed():
    c,a=fixture();a['judgments'][0]['outcomes'][0]['constraints']=[]
    with pytest.raises(ValueError,match='qualifier'):validate_annotation(c,a)
    c,a=fixture();a['judgments'].pop()
    with pytest.raises(ValueError):validate_annotation(c,a)


def test_claimed_evidence_must_exist_in_the_specific_action_description():
    c,a=fixture();a['judgments'][0]['outcomes'][0]['constraints'][0]=dict(constraint_id='hourly',**claim('explicit',['hourly weather updates']))
    with pytest.raises(ValueError,match='literally'):validate_annotation(c,a)


def test_alternative_intentions_are_not_automatically_unioned_as_gold():
    c,a=fixture();a['intent_status']='needs_clarification'
    r=validate_annotation(c,a)
    assert r['candidate_valid_option_ids'] is None and r['status']=='needs_clarification'


def test_unknown_capability_is_not_silently_labeled_no_match():
    c,a=fixture();a['judgments'][0]['outcomes'][0]['constraints'][0]=dict(constraint_id='hourly',**claim('unknown',[]))
    r=validate_annotation(c,a)
    assert r['status']=='annotation_unresolved' and r['candidate_valid_option_ids'] is None
    assert r['unresolved_option_ids']==['current']


def test_same_case_id_with_changed_request_or_menu_cannot_reuse_annotation():
    c,a=fixture();c['request']='Get current weather'
    with pytest.raises(ValueError,match='exact request'):validate_annotation(c,a)


def test_whitespace_only_literal_evidence_is_rejected():
    c,a=fixture();a['judgments'][0]['outcomes'][0]['operation']['evidence']=[' ']
    with pytest.raises(ValueError,match='literally'):validate_annotation(c,a)
