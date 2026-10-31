import pytest
import torch

from yus.compression import factors, install_factor, kd_loss


def test_full_rank_factorization_preserves_embedding_lookup():
    from types import SimpleNamespace
    original=torch.nn.Embedding(7,4,padding_idx=0)
    model=[SimpleNamespace(auto_model=SimpleNamespace(embeddings=SimpleNamespace(word_embeddings=original)))]
    initial=factors(original.weight,4)
    install_factor(model,4,initial)
    ids=torch.tensor([0,2,6])
    assert torch.allclose(model[0].auto_model.embeddings.word_embeddings(ids),original(ids),atol=1e-5)


def test_kd_has_correct_direction_and_finite_gradient():
    teacher=torch.tensor([[3.,-1.,0.]])
    same=teacher.clone().requires_grad_()
    different=torch.tensor([[-1.,3.,0.]],requires_grad=True)
    assert abs(float(kd_loss(same,teacher).detach()))<1e-5
    loss=kd_loss(different,teacher)
    assert loss>0
    loss.backward()
    assert torch.isfinite(different.grad).all()


def test_invalid_rank_rejected():
    with pytest.raises(ValueError):factors(torch.ones(3,4),5)
