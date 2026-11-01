from collections import OrderedDict
import pytest
from yus.batching_diagnostic import BatchedEncoder
from yus.experiment_worker import Encoder
from yus.failure_diagnostic import stats


def harness():
    torch=pytest.importorskip('torch')
    class Harness:
        def __init__(self):self.cache=OrderedDict();self.calls=[]
        def validate(self,text,role):
            if text=='invalid':raise ValueError('Invalid input')
        def vectors(self,texts,role):
            self.calls.append((list(texts),role))
            return torch.tensor([[float(sum(map(ord,t))),1.,2.] for t in texts])
    return Harness(),torch


@pytest.mark.parametrize("encoder", [Encoder, BatchedEncoder])
def test_missing_actions_are_encoded_in_one_batch_and_cached_by_text(encoder):
    h,torch=harness();options=[{'text':'alpha'},{'text':'beta'},{'text':'gamma'}]
    encoder.prepare(h,options)
    assert h.calls==[(['alpha','beta','gamma'],'action')]
    assert torch.equal(h.cache['beta'],torch.tensor([[float(sum(map(ord,'beta'))),1.,2.]]))
    encoder.prepare(h,options)
    assert len(h.calls)==1 and list(h.cache)==['alpha','beta','gamma']


@pytest.mark.parametrize("encoder", [Encoder, BatchedEncoder])
def test_requested_oldest_hit_survives_new_insertions_at_capacity(encoder):
    h,torch=harness()
    for i in range(256):h.cache[str(i)]=torch.tensor([[float(i),1.,2.]])
    old=h.cache['0'].clone();encoder.prepare(h,[{'text':'new'},{'text':'0'}])
    assert len(h.cache)==256 and '1' not in h.cache
    assert torch.equal(h.cache['0'],old)
    assert list(h.cache)[-2:]==['new','0'] and h.calls==[(['new'],'action')]


@pytest.mark.parametrize("encoder", [Encoder, BatchedEncoder])
def test_duplicate_pending_text_is_encoded_once_and_validation_precedes_inference(encoder):
    h,_=harness();encoder.prepare(h,[{'text':'same'},{'text':'same'}])
    assert h.calls==[(['same'],'action')] and len(h.cache)==1
    h,_=harness()
    with pytest.raises(ValueError):encoder.prepare(h,[{'text':'good'},{'text':'invalid'}])
    assert not h.calls and not h.cache


def test_diagnostic_distribution_handles_empty_and_single_observation():
    assert stats([]) is None
    assert stats([.25])=={'n':1,'mean':.25,'std':0.,'min':.25,'p05':.25,'median':.25,'p95':.25,'max':.25}
