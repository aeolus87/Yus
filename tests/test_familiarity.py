import numpy as np
import pytest

from yus.familiarity import familiarity


def test_closest_example_and_chunk_boundary():
    references = np.array([[1.,0.],[0.,1.]])
    features = np.tile([[.6,.8]],(65,1))
    assert np.allclose(familiarity(features,references),.8)
    assert familiarity(np.array([[-1.,0.]]),references)[0] == 0


def test_invalid_reference_or_nonfinite():
    with pytest.raises(ValueError):
        familiarity(np.ones((1,2)),np.empty((0,2)))
    with pytest.raises(ValueError):
        familiarity(np.array([[float('nan'),0]]),np.ones((1,2)))
