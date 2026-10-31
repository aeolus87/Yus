import numpy as np
from yus.support_audit import frontier


def test_frontier_never_splits_ties_and_includes_none_all():
    score=np.array([.8,.4,.8,.2]);good=np.array([True,True]);labels=['x','y']
    curve,result=frontier(score,good,labels,.5,.1)
    assert np.isinf(curve['threshold'][0])
    assert curve['useful'].tolist()==[0,.5,1,1]
    assert curve['ood_macro'].tolist()==[0,.5,.5,1]
    assert not result['feasible'] and result['minimum_macro_ood_at_useful_floor']==.5
    assert result['maximum_useful_at_macro_ood_ceiling']==0


def test_frontier_macro_weights_each_unknown_intent_equally():
    score=np.array([.8,.7,.6,.5]);good=np.array([True]);labels=['a','b','b']
    curve,result=frontier(score,good,labels,1,.1)
    assert curve['ood_macro'].tolist()==[0,0,.5,.75,1]
    assert result['feasible'] and result['minimum_macro_ood_at_useful_floor']==0
    assert result['maximum_useful_at_macro_ood_ceiling']==1
