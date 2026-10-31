import numpy as np
from yus.relative_support import ratios


def test_ratio_uses_classifier_choice_even_when_neighbor_disagrees():
    ref=np.array([[1.,0.],[0.,1.]],dtype=np.float32);query=np.array([[.99,.1]],dtype=np.float32)
    head={'classes':['a','b'],'coefficients':[[0.,0.],[0.,0.]],'intercept':[0.,1.]}
    result=ratios(query,ref,head,['a','b'])
    assert result['choices'].tolist()==[1]
    assert result['nearest_same'].tolist()==[1] and result['nearest_other'].tolist()==[0]
    assert result['ratio'][0]<1


def test_zero_same_distance_is_finite_and_ties_choose_first_reference():
    ref=np.array([[1.,0.],[1.,0.],[0.,1.]],dtype=np.float32);query=ref[:1]
    head={'classes':['a','b'],'coefficients':[[0.,0.],[0.,0.]],'intercept':[1.,0.]}
    result=ratios(query,ref,head,['a','a','b'])
    assert result['distance_same'][0]==0 and np.isfinite(result['ratio'][0])
    assert result['nearest_same'].tolist()==[0]
