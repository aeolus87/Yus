from copy import deepcopy
import pytest
from yus.training_label_audit import audit_join, validate_review


def fixture():
    packet=[{'id':'audit-1','request':'Show balance','options':[{'id':'choice-1','text':'Get balance'},{'id':'choice-2','text':'Transfer money'}]}]
    mapping=[{'audit_id':'audit-1','training_id':'original','option_id_map':{'choice-1':'balance','choice-2':'transfer'}}]
    train=[{'id':'original','request':'Show balance','options':[{'id':'transfer','text':'Transfer money'},{'id':'balance','text':'Get balance'}],'valid_option_ids':['balance'],'annotation_authority':'owner-reviewed'}]
    r={'packet_sha256':'abc','reviews':[{'id':'audit-1','valid_option_ids':['choice-1'],'eligibility':'eligible','reason':'Explicit balance retrieval','ambiguity_flags':[],'requested_operation':'Retrieve balance','coverage_condition':'Balance promised'}]}
    return packet,mapping,train,r


def test_complete_review_rejects_duplicates_foreign_actions_and_wrong_packet():
    p,_,_,r=fixture()
    assert validate_review(r,p,'abc')['audit-1']['valid_option_ids']==['choice-1']
    for field,value in [('packet_sha256','wrong'),('reviews',[])]:
        changed=deepcopy(r);changed[field]=value
        with pytest.raises(ValueError):validate_review(changed,p,'abc')
    changed=deepcopy(r);changed['reviews'][0]['valid_option_ids']=['not-offered']
    with pytest.raises(ValueError):validate_review(changed,p,'abc')
    changed=deepcopy(r);changed['reviews'][0]['valid_option_ids']=['choice-1','choice-1']
    with pytest.raises(ValueError):validate_review(changed,p,'abc')


def test_option_reordering_preserves_original_authority_and_disagreement():
    p,m,t,r=fixture();before=deepcopy(t)
    a=validate_review(r,p,'abc');other=deepcopy(r);other['reviews'][0]['valid_option_ids']=[]
    b=validate_review(other,p,'abc');out=audit_join(p,m,t,a,b)
    assert out['categories']=={'reviewers_disagree_one_matches_existing':1}
    assert out['rows'][0]['authority']=='owner-reviewed' and out['triage_cases']==1
    assert t==before


def test_join_rejects_any_changed_visible_menu_or_request():
    p,m,t,r=fixture();a=validate_review(r,p,'abc')
    for key in ['request','menu']:
        changed=deepcopy(p)
        if key=='request':changed[0]['request']='Move money'
        else:changed[0]['options'][0]['text']='Get transaction history'
        with pytest.raises(ValueError):audit_join(changed,m,t,a,a)


def test_agreement_with_existing_still_preserves_ambiguity_flags():
    p,m,t,r=fixture();r['reviews'][0]['ambiguity_flags']=['Scope needs clarification']
    a=validate_review(r,p,'abc');out=audit_join(p,m,t,a,a)
    assert out['both_match_existing']==1 and out['triage_cases']==1 and out['flagged_cases']==1
