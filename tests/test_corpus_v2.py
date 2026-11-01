from yus.corpus_v2 import Groups,immutable,canonical
import pytest


def test_api_components_are_transitive_and_deterministic():
    g=Groups();g.union('row-a','tool-x');g.union('row-b','tool-y');g.union('row-bridge','tool-x');g.union('row-bridge','tool-y')
    assert g.find('row-a')==g.find('row-b')
    assert g.find('heldout-unrelated')!=g.find('row-a')
    h=Groups()
    for a,b in [('row-bridge','tool-y'),('row-b','tool-y'),('row-bridge','tool-x'),('row-a','tool-x')]:h.union(a,b)
    assert h.find('row-a')==g.find('row-a')


def test_frozen_artifact_cannot_be_replaced_with_new_labels(tmp_path):
    p=tmp_path/'frozen.json';digest=immutable(p,{'labels':['a']})
    assert immutable(p,{'labels':['a']})==digest
    with pytest.raises(ValueError,match='Frozen artifact differs'):immutable(p,{'labels':['b']})


def test_request_normalization_catches_case_spacing_and_unicode_aliases():
    assert canonical('  FIND  ＢＵＳＥＳ ') == canonical('find buses')


def test_review_validation_rejects_omissions_duplicates_and_invalid_action_ids(tmp_path):
    from yus.corpus_qualification import judgments
    import json
    packet={'a':{'options':[{'id':'x'}]}}
    path=tmp_path/'review.json'
    def check(records):
        path.write_text(json.dumps({'packet_sha256':'bound','records':records}))
        return judgments(path,packet,'bound')
    valid={'id':'a','valid_option_ids':['x'],'eligibility':'eligible','reason':'Explicit requested operation'}
    assert check([valid])['a']==valid
    for rows in [[],[valid,valid],[{**valid,'valid_option_ids':['invented']}],[{**valid,'eligibility':'unrecognized'}]]:
        with pytest.raises(ValueError):check(rows)


def test_real_corpus_retains_owner_labels_and_raw_pre_adjudication_agreement():
    from yus.corpus_qualification import assess
    from yus.corpus_v2 import read,ROOT
    data,a,decisions=assess()
    seed=read(ROOT/'benchmarks/challenges/applicability-v2-owner-seed.json')
    current={r['id']:r for r in data['cases']}
    for row in seed['cases']:
        assert current[row['id']]['valid_option_ids']==row['valid_option_ids']
        assert current[row['id']]['split']=='train'
    assert a['review_attempts']==450 and a['initial_review_disagreements']==13
    assert a['independent_exact_agreement']==437/450
    assert all(d['resolved'] for d in decisions)
    assert sum(a['counts'].values())==470 and a['quarantined']==13
    assert a['overlaps']==[] and all(a['gates'][s+'_minimum_cases'] for s in a['counts'])
    assert not a['training_started'] and not a['protected_confirmation_opened']
    assert data['annotation_status']=='AI-reviewed-provisional'


@pytest.mark.parametrize('target,mutation,reason',[
    ('blind-packet.json','packet_text','Visible packet differs'),
    ('construction-final.json','case_split','Final construction differs'),
    ('adjudication-review-c.json','reviewer_identity','Adjudicator must be distinct'),
])
def test_qualification_rejects_metadata_tampering_even_with_original_review_ids(monkeypatch,target,mutation,reason):
    from copy import deepcopy
    from yus import corpus_qualification as q
    actual=q.read
    def tampered(path):
        value=actual(path)
        if path.name==target:
            value=deepcopy(value)
            if mutation=='packet_text':value[0]['request']='A different unreviewed request'
            if mutation=='case_split':value['selected'][0]['split']='evaluation' if value['selected'][0]['split']=='train' else 'train'
            if mutation=='reviewer_identity':value['reviewer']=actual(q.OUT/'blind-review-a.json')['reviewer']
        return value
    monkeypatch.setattr(q,'read',tampered)
    with pytest.raises(ValueError,match=reason):q.assess()
