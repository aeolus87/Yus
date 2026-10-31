import numpy as np
from yus.gate_diagnostic import margin,quality


def test_margin_handles_negative_scores_ties_and_two_classes():
    assert np.array_equal(margin(np.array([[-8.,-2.,-5.],[4.,4.,-1.]])),[3.,0.])
    assert np.array_equal(margin(np.array([[-9.,-2.],[1.,-3.]])),[7.,4.])


def test_ranking_tie_break_does_not_change_threshold_acceptance():
    rows=[{'id':'z'},{'id':'a'},{'id':'m'}]
    metrics,accepted,order=quality(rows,np.array([True,False,True]),np.array([.5,.5,.1]),.5)
    assert order.tolist()==[1,0,2]
    assert accepted.tolist()==[True,True,False]
    assert metrics['accepted']==2 and metrics['correct_accepted']==1
