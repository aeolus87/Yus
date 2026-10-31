import torch

from yus.adequacy import raw_forward,objective,Cache
from yus.adequacy_data import canonical,bank_partition


def test_group_split_ignores_label_and_keeps_unicode_variants_together():
    rows=[{'text':' ＣＡＲＤ   Problem ','category':'a'},{'text':'card problem','category':'b'}]
    assert canonical(rows[0]['text'])==canonical(rows[1]['text'])
    partitions=bank_partition(rows)
    assert sorted(len(v) for v in partitions.values())==[0,0,0,2]


def test_ce_uses_raw_pooled_features_and_unconstrained_logits():
    raw=torch.tensor([[3.,0.],[0.,4.]],requires_grad=True)
    head=torch.nn.Linear(2,2,bias=False)
    with torch.no_grad():head.weight.copy_(torch.eye(2))
    y=torch.tensor([0,1])
    loss,ce,sc,logits=objective(raw,head,y,'ce')
    assert torch.equal(logits,raw) and sc==0 and loss==ce
    assert torch.allclose(loss,torch.nn.functional.cross_entropy(raw,y))
    loss.backward();assert torch.isfinite(raw.grad).all() and raw.grad.abs().sum()>0


def test_raw_pooling_ignores_normalized_sentence_output_and_padding():
    class Fake:
        def __call__(self,features):
            return {'token_embeddings':torch.tensor([[[2.,0.],[4.,0.],[100.,0.]]]),'sentence_embedding':torch.tensor([[1.,0.]])}
    assert torch.equal(raw_forward(Fake(),{'attention_mask':torch.tensor([[1,1,0]])}),torch.tensor([[3.,0.]]))


def test_cached_batch_trims_only_padding():
    cache=object.__new__(Cache)
    cache.features={'input_ids':torch.tensor([[1,2,0,0],[1,2,3,0]]),'attention_mask':torch.tensor([[1,1,0,0],[1,1,1,0]])}
    batch=cache.batch([0],'cpu')
    assert batch['input_ids'].tolist()==[[1,2]]
