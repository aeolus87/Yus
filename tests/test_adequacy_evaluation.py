import numpy as np

from yus.adequacy_evaluate import unit,normalized_scores,evaluate_arrays
from yus.adequacy_audit import paired_effect


def test_rejection_cosine_normalizes_raw_classifier_features():
    score=normalized_scores(np.array([[3.,3.]]),np.array([[7.,0.],[0.,9.]]))
    assert np.allclose(score,[2**-.5])
    assert np.allclose(unit(np.array([[3.,4.]])),[[.6,.8]])


def test_raw_logits_and_known_ood_accounting_are_separate():
    head={'classes':['a','b'],'coefficients':[[1.,0.],[0.,1.]],'intercept':[0.,0.]}
    job={'probe':head,'native':None}
    rows=[{'id':'1','text':'first','category':'a'},{'id':'2','text':'second','category':'b'},
          {'id':'3','text':'outside','category':'oos'}]
    arrays,predictions,metrics=evaluate_arrays(rows,np.array([[3.,0.],[0.,4.],[.1,.1]]),np.eye(2),job,.9)
    assert arrays['logits'][0,0]==3 and arrays['logits'][1,1]==4
    assert metrics['known_n']==2 and metrics['known_correct']==2
    assert metrics['unknown_accepted']==0 and metrics['correct_accepted']==2
    assert predictions[-1]['accepted'] is False


def test_paired_group_bootstrap_zero_and_constant_effect():
    rows=[{'text':' A  text','category':'a'},{'text':'a text','category':'a'},
          {'text':'other','category':'b'}]
    zeros=np.zeros((3,3));ones=np.ones((3,3))
    same=paired_effect(rows,zeros,zeros)
    assert same['mean_difference']==0 and same['paired_group_bootstrap_95']==[0.,0.]
    improved=paired_effect(rows,zeros,ones)
    assert improved['canonical_groups']==2 and improved['paired_group_bootstrap_95']==[1.,1.]
