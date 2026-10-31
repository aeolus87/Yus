import torch
from yus import adequacy
from yus.projector_experiment import loss


def test_projected_supcon_reaches_encoder_and_projector_but_not_unused_head():
    torch.manual_seed(9)
    raw=torch.randn(8,384,requires_grad=True);head=torch.nn.Linear(384,4)
    g=torch.nn.Sequential(torch.nn.Linear(384,384),torch.nn.ReLU(),torch.nn.Linear(384,128))
    y=torch.tensor([0,0,1,1,2,2,3,3]);total,ce,sc,_=loss(raw,head,g,y,'projected_supcon');total.backward()
    assert torch.isfinite(raw.grad).all() and raw.grad.norm()>0
    assert g[0].weight.grad.norm()>0 and head.weight.grad is None
    assert ce.item()==0 and total.item()==sc.item()


def test_direct_hybrid_matches_existing_objective():
    torch.manual_seed(4);raw=torch.randn(8,384);head=torch.nn.Linear(384,4);y=torch.tensor([0,0,1,1,2,2,3,3])
    left=loss(raw,head,None,y,'direct_hybrid');right=adequacy.objective(raw,head,y,'hybrid')
    assert all(torch.allclose(a,b) for a,b in zip(left,right))
