from copy import deepcopy
import pytest
from yus.compact_input_diagnostic import build_cases, traces


def pair():
    old={'id':'d1','request':'Find a supported action','options':[{'id':'a','text':'Action A'},{'id':'b','text':'Action B'}]}
    new=deepcopy(old);new['options'][0]['text']='Action A with documented condition'
    return {'id':'d1','old':old,'enriched':new}


def test_same_reference_and_full_options_are_used_for_both_arms():
    p=pair();refs=[{'id':'d1','valid_option_ids':['a','b']}]
    a=build_cases([p],refs,'old');b=build_cases([p],refs,'enriched')
    assert a[0]['valid_option_ids']==b[0]['valid_option_ids']==['a','b']
    assert len(a[0]['options'])==len(b[0]['options'])==2
    p['enriched']['options'].reverse()
    with pytest.raises(ValueError,match='identical'):build_cases([p],refs,'enriched')


def test_no_match_scores_do_not_become_acceptance_or_accuracy_claims():
    c=build_cases([pair()],[{'id':'d1','valid_option_ids':[]}],'old')
    r=traces(c,[{'id':'d1','scores':{'a':.9,'b':.1}}])[0]
    assert r['strict_reference_choice_hit'] is None and r['reference_kind']=='no_action_supported'
    assert 'no refusal cutoff' in r['no_match_note']


def test_ties_cannot_count_as_strict_reference_hits():
    c=build_cases([pair()],[{'id':'d1','valid_option_ids':['a']}],'old')
    r=traces(c,[{'id':'d1','scores':{'a':.5,'b':.5}}])[0]
    assert r['tie'] is True and r['strict_reference_choice_hit'] is False
    with pytest.raises(ValueError,match='full'):traces(c,[{'id':'d1','scores':{'a':.5}}])
