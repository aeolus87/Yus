import torch
import pytest

from yus.contrastive import contrastive_loss
from yus.token_matching import maxsim,score_loss


def test_masked_padding_cannot_win_against_negative_true_match():
    q=torch.tensor([[[1.,0.],[0.,1.]]])
    r=torch.tensor([[[-1.,0.],[1.,0.]]])
    assert maxsim(q,torch.tensor([[True,False]]),r,torch.tensor([[True,False]])).item()==-1.


def test_query_average_and_finite_gradients():
    q=torch.tensor([[[1.,0.],[0.,1.]]],requires_grad=True)
    r=torch.tensor([[[1.,0.]]],requires_grad=True)
    value=maxsim(q,torch.ones((1,2),dtype=torch.bool),r,torch.ones((1,1),dtype=torch.bool))
    assert value.item()==.5
    value.sum().backward()
    assert torch.isfinite(q.grad).all() and torch.isfinite(r.grad).all()


def test_pooled_score_loss_matches_existing_contrastive_objective():
    x=torch.nn.functional.normalize(torch.randn(6,4),dim=1)
    labels=torch.tensor([0,0,1,1,2,2])
    assert torch.allclose(score_loss(x@x.T,labels),contrastive_loss(x,labels),atol=1e-6)


def test_empty_content_rejected():
    with pytest.raises(ValueError):
        maxsim(torch.ones(1,2,3),torch.zeros(1,2,dtype=torch.bool),torch.ones(1,2,3),torch.ones(1,2,dtype=torch.bool))
