import numpy as np
import pytest
import torch
from yus.layer_support import pool_hidden, rows


def test_pooling_ignores_padding_and_keeps_instruction_tokens():
    hidden = torch.tensor([[[1.,3.],[3.,5.],[999.,999.]]])
    mask = torch.tensor([[1,1,0]])
    assert torch.equal(pool_hidden(hidden,mask),torch.tensor([[2.,4.]]))


def test_reserved_partition_cannot_be_requested():
    for name in ['test','final_unknown','official_test']:
        with pytest.raises(ValueError,match='Reserved'): rows(name)
