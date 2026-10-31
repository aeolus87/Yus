import pytest

from yus.challenge import evaluate


def test_unknowns_and_confident_mistakes_are_not_counted_as_correct():
    cases=[{'id':'a','slice':'clean','group':'a','gold':'a'}, {'id':'b','slice':'ood_far','group':'b','gold':None}]
    predictions=[{'id':c['id'],'choice':'a','probabilities':{'a':.95,'b':.05}} for c in cases]
    r=evaluate(cases,predictions)
    assert r['slices']['clean']['correct']==1
    assert r['slices']['ood_far']['semantic_rejections']==0
    assert r['hypothetical_thresholds'][0]['wrong_accepted']==1
    assert r['hypothetical_thresholds'][0]['accepted_error_rate']==.5


def test_incomplete_challenge_and_duplicate_predictions_fail():
    cases=[{'id':'a','slice':'clean','group':'a','gold':'a'}]
    with pytest.raises(ValueError):evaluate(cases,[])
    with pytest.raises(ValueError):evaluate(cases,[{'id':'wrong','error':'failed'}])


def test_failed_outputs_do_not_earn_accuracy_credit():
    cases=[{'id':'a','slice':'clean','group':'a','gold':'a'}]
    r=evaluate(cases,[{'id':'a','error':'timeout'}])
    assert r['slices']['clean']['correct']==0
    assert r['slices']['clean']['errors']==1
