import math
from collections import Counter
import pytest
from yus.satisfaction_training import batches,balanced_hinge,cutoff,fitted_pair_loss

def cases(n):
    return [{'id':str(i),'request':'request '+str(i),'options':[{'id':'a','text':'first'},{'id':'b','text':'second'}],
             'valid_option_ids':['a'] if i<n//2 else []}for i in range(n)]

def test_balanced_schedule_exact_exposure_and_no_eval_rows():
    fit=cases(64);schedule=list(batches(fit));assert len(schedule)==128
    assert all(sum(bool(c['valid_option_ids'])for c in b)==4 and len(b)==8 for _,b in schedule)
    assert set(Counter(c['id']for _,b in schedule for c in b).values())=={16}
    assert [[c['id']for c in b]for _,b in schedule]==[[c['id']for c in b]for _,b in batches(fit)]

def test_hinge_class_balance_and_gradient_direction_without_model_or_optimizer():
    import torch
    scores=torch.tensor([.6,.8,.1,-.4],requires_grad=True);labels=torch.tensor([True,False,False,False])
    loss=balanced_hinge(scores,labels)
    assert loss.item()==pytest.approx(.5*.4+.5*.6/3)
    loss.backward();assert scores.grad[0]<0 and scores.grad[1]>0 and scores.grad[2]==scores.grad[3]==0

def test_calibration_uses_only_known_none_and_mismatched_rows_fail():
    c=cases(16);rows=[{'id':x['id'],'scores':{'a':.9 if x['valid_option_ids']else .6,'b':.2}}for x in c]
    assert cutoff(c,rows)==math.nextafter(.6,math.inf)
    rows[-1]['id']='other'
    with pytest.raises(ValueError):cutoff(c,rows)

def test_multiple_valid_tools_are_both_positive_in_fit_objective():
    c=[{'id':'x','options':[{'id':'a'},{'id':'b'}],'valid_option_ids':['a','b']},{'id':'y','options':[{'id':'a'},{'id':'b'}],'valid_option_ids':[]}]
    r=[{'id':'x','scores':{'a':.8,'b':.6}},{'id':'y','scores':{'a':.1,'b':.4}}]
    assert fitted_pair_loss(c,r)==pytest.approx(.5*.3+.5*.1)

def test_loader_rejects_oracle_fields_and_unknown_supervision(tmp_path,monkeypatch):
    import json
    import yus.satisfaction_training as module
    data=[json.loads(line)for line in (module.DATA/'train.jsonl').read_text().splitlines()]
    monkeypatch.setattr(module,'DATA',tmp_path)
    def save():
        (tmp_path/'train.jsonl').write_text('\n'.join(json.dumps(r)for r in data)+'\n')
    data[0]['input']['review_evidence']='gold answer';save()
    with pytest.raises(ValueError,match='oracle'):module.split_cases('train')
    del data[0]['input']['review_evidence'];data[0]['target']['label_state']='undetermined';save()
    with pytest.raises(ValueError,match='Unknown'):module.split_cases('train')
