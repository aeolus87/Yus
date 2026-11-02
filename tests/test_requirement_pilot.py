from copy import deepcopy
import pytest
from yus.capability_contract import case_binding
from yus.requirement_pilot import validate_review


def fixture():
    case={'id':'example','request':'Give hourly weather','options':[{'id':'yes','text':'Get hourly weather forecasts.'},{'id':'only-now','text':'Get weather for the current instant only.'},{'id':'vague','text':'Fetch weather data.'}]}
    statuses={'yes':'supported','only-now':'incompatible','vague':'undocumented'}
    row={'id':'example','case_sha256':case_binding(case),'intent_status':'clear','intent_reason':'Hourly weather requested','missing_argument_values':[],
         'outcomes':[{'outcome_id':'weather','operation':'Get weather','request_evidence':['weather'],'requirements':[{'requirement_id':'hourly','text':'Hourly granularity','request_evidence':['hourly']}]}],'judgments':[]}
    for o in case['options']:
        row['judgments'].append({'option_id':o['id'],'outcomes':[{'outcome_id':'weather',
          'operation':{'status':'supported','evidence':[o['text']],'reason':'Weather explicitly named'},
          'requirements':[{'requirement_id':'hourly','status':statuses[o['id']],'evidence':[o['text']],'reason':'Hourly explicitly supported, incompatible with instant-only, or undocumented'}]}]})
    return case,{'packet_sha256':'sealed','reviews':[row]}


def test_documentation_gap_is_not_silently_a_negative_or_a_complete_gold_set():
    c,r=fixture();result=validate_review(r,[c],'sealed')['example']
    assert result['option_statuses']=={'yes':'supported','only-now':'incompatible','vague':'undocumented'}
    assert result['documented_supported_ids']==['yes']
    assert result['case_status']=='undocumented' and not result['complete_description_set_determined']


def test_missing_argument_values_do_not_veto_available_capability():
    c,r=fixture();r['reviews'][0]['missing_argument_values']=['location']
    result=validate_review(r,[c],'sealed')['example']
    assert result['option_statuses']['yes']=='supported' and result['missing_argument_values']==['location']


def test_requested_condition_cannot_be_omitted_from_any_action_assessment():
    c,r=fixture();r['reviews'][0]['judgments'][0]['outcomes'][0]['requirements']=[]
    with pytest.raises(ValueError,match='condition'):validate_review(r,[c],'sealed')


def test_claims_cannot_use_evidence_from_another_action_or_unquoted_request():
    c,r=fixture();r['reviews'][0]['judgments'][2]['outcomes'][0]['requirements'][0]['evidence']=['hourly']
    with pytest.raises(ValueError,match='literally'):validate_review(r,[c],'sealed')
    c,r=fixture();r['reviews'][0]['outcomes'][0]['requirements'][0]['request_evidence']=['daily']
    with pytest.raises(ValueError):validate_review(r,[c],'sealed')


def test_ambiguous_intent_is_not_a_determined_action_set():
    c,r=fixture();r['reviews'][0]['intent_status']='needs_clarification'
    result=validate_review(r,[c],'sealed')['example']
    assert result['case_status']=='needs_clarification' and not result['complete_description_set_determined']


def test_packet_coverage_and_exact_case_binding_are_required():
    c,r=fixture();other=deepcopy(c);other['request']='Get current weather'
    with pytest.raises(ValueError,match='binding'):validate_review(r,[other],'sealed')
    r['reviews']*=2
    with pytest.raises(ValueError,match='Unique'):validate_review(r,[c],'sealed')
