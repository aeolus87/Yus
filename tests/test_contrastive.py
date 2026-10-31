import pytest
import torch

from yus.contrastive import contrastive_loss


def test_loss_prefers_same_label_neighbors_and_has_finite_gradient():
    labels=torch.tensor([0,0,1,1])
    good=torch.tensor([[1.,0.],[.9,.1],[0.,1.],[.1,.9]],requires_grad=True)
    bad=good.detach()[torch.tensor([0,2,1,3])]
    loss=contrastive_loss(good,labels)
    assert loss < contrastive_loss(bad,labels)
    loss.backward()
    assert torch.isfinite(good.grad).all()


def test_missing_positive_rejected():
    with pytest.raises(ValueError):
        contrastive_loss(torch.eye(2),torch.tensor([0,1]))
