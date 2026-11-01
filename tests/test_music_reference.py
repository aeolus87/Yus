import numpy as np
import pytest

from yus.music_reference import grid_summary,LABEL


def test_grid_distinguishes_oracle_coverage_from_competing_root_matches():
    rr=[{'id':str(i),'text':str(i),'category':LABEL if i<18 else 'other'} for i in range(220)]
    plan={'queries':list(range(205,220)),'references':list(range(205)),
          'threshold':0.,'original_cells':[{'row':i,'column':0,'stratum':'positive'} for i in range(15)]}
    scores=np.full((15,205),-2.);scores[:,1]=1.;scores[:,18]=3.
    orders=np.stack([scores,scores])
    result=grid_summary(scores,orders,rr,plan)
    assert result['original_rejected_with_accepted_same_reference']==15
    assert result['top1_same_root_queries']==0
    assert result['queries_with_any_other_root_accepted']==15
    assert result['reference_sensitive_queries']==15
    assert result['queries'][0]['original_positive_same_root_midrank_percentile']==.5*17/18


def test_grid_rejects_inconsistent_order_average():
    with pytest.raises(ValueError,match='Grid shape/mean'):
        grid_summary(np.zeros((15,205)),np.ones((2,15,205)),[],{})
