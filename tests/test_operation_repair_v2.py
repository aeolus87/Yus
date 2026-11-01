import numpy as np

from yus import operation_repair as original
from yus import operation_repair_v2 as corrected


def test_mechanical_successor_retains_scientific_spec_and_sampler():
    assert corrected.SPEC == original.SPEC
    assert corrected.TRAIN == original.TRAIN and corrected.EVAL == original.EVAL
    assert corrected.ROOT != original.ROOT and corrected.FREEZE != original.FREEZE
    old = [{'anchor_root': c, 'stratum': s, 'target': int(s == 'positive')}
           for c in original.CLASSES for s in ['positive', 'random', 'hard']]
    authored = [{'anchor_root': c, 'target': y} for c in original.CLASSES for y in [0, 1]]
    for arm in ['replay', 'repair']:
        plans = {'old_replay': old, 'authored_train': authored}
        assert corrected.training_schedule(plans, arm) == original.training_schedule(plans, arm)


def test_training_path_keeps_labels_aligned_with_mixed_reverse_rows():
    archive = {}
    for part, width in [('old', 2), ('authored', 4)]:
        archive[part+'_input_ids'] = np.arange(2*width, dtype=np.int64).reshape(2, width)
        archive[part+'_attention_mask'] = np.ones((2, width), dtype=np.int64)
        archive[part+'_token_type_ids'] = np.zeros((2, width), dtype=np.int64)
    plans = {'old': [{'target': 1}], 'authored': [{'target': 0}]}
    arrays, labels = corrected.training_arrays(archive, plans, [('old', 0, True), ('authored', 0, False)])
    assert arrays['input_ids'].tolist() == [[2, 3, 0, 0], [0, 1, 2, 3]]
    assert arrays['attention_mask'].tolist() == [[1, 1, 0, 0], [1, 1, 1, 1]]
    assert labels.dtype == np.float32 and labels.tolist() == [1., 0.]
