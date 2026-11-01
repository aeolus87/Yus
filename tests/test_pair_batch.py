import numpy as np
import pytest

from yus.pair_batch import mixed_pair_batch


def archive():
    return {
        'old_input_ids': np.array([[11, 12, 99], [21, 22, 99]], dtype=np.int64),
        'old_attention_mask': np.array([[1, 1, 0], [1, 1, 0]], dtype=np.int64),
        'old_token_type_ids': np.array([[0, 1, 0], [0, 1, 0]], dtype=np.int64),
        'new_input_ids': np.array([[31, 32, 33, 34, 35, 99], [41, 42, 43, 44, 45, 99]], dtype=np.int64),
        'new_attention_mask': np.array([[1, 1, 1, 1, 1, 0], [1, 1, 1, 1, 1, 0]], dtype=np.int64),
        'new_token_type_ids': np.array([[0, 0, 1, 1, 1, 0], [0, 0, 1, 1, 1, 0]], dtype=np.int64),
    }


def test_mixed_widths_preserve_active_tokens_directions_and_pad_semantics():
    a = archive(); before = {k: v.copy() for k, v in a.items()}
    out = mixed_pair_batch(a, {'old': 1, 'new': 1}, [('old', 0, True), ('new', 0, False)], pad_token_id=7)
    assert out['input_ids'].tolist() == [[21, 22, 7, 7, 7], [31, 32, 33, 34, 35]]
    assert out['attention_mask'].tolist() == [[1, 1, 0, 0, 0], [1, 1, 1, 1, 1]]
    assert out['token_type_ids'].tolist() == [[0, 1, 0, 0, 0], [0, 0, 1, 1, 1]]
    assert all(np.array_equal(a[k], before[k]) for k in a)


def test_homogeneous_batch_trims_to_actual_tokens_not_archive_width():
    out = mixed_pair_batch(archive(), {'old': 1}, [('old', 0, False), ('old', 0, True)], pad_token_id=0)
    assert out['input_ids'].tolist() == [[11, 12], [21, 22]]
    assert all(v.shape == (2, 2) for v in out.values())


def test_invalid_masks_and_pair_indices_fail_before_model_work():
    a = archive(); a['old_attention_mask'][0] = [1, 0, 1]
    with pytest.raises(ValueError, match='right-padded'):
        mixed_pair_batch(a, {'old': 1}, [('old', 0, False)], pad_token_id=0)
    with pytest.raises(ValueError, match='index/direction'):
        mixed_pair_batch(archive(), {'old': 1}, [('old', 1, False)], pad_token_id=0)


def test_observed_44_and_49_cache_widths_make_a_valid_45_token_batch():
    a = {}
    for part, width, length in [('old', 44, 44), ('new', 49, 45)]:
        a[part+'_input_ids'] = np.arange(2*width, dtype=np.int64).reshape(2, width)
        a[part+'_attention_mask'] = np.tile(np.r_[np.ones(length, dtype=np.int64), np.zeros(width-length, dtype=np.int64)], (2, 1))
        a[part+'_token_type_ids'] = np.zeros((2, width), dtype=np.int64)
    out = mixed_pair_batch(a, {'old': 1, 'new': 1}, [('old', 0, True), ('new', 0, False)], pad_token_id=0)
    assert all(v.shape == (2, 45) for v in out.values())
    assert out['input_ids'][0].tolist() == list(range(44, 88))+[0]
    assert out['input_ids'][1].tolist() == list(range(45))
    assert out['attention_mask'].sum(axis=1).tolist() == [44, 45]
