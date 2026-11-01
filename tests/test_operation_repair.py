import copy

import numpy as np
import pytest

from yus import operation_repair as r
from yus.projector_data import read


def test_duplicate_between_authored_splits_is_rejected():
    train, evaluation = read(r.TRAIN), read(r.EVAL)
    r.validate_data(train, evaluation)
    evaluation['queries'][0]['text'] = train['queries'][0]['text']
    with pytest.raises(ValueError, match='duplicate/leakage'):
        r.validate_data(train, evaluation)


def test_mean_reference_choice_and_pair_cutoff_are_independent():
    d = {'queries': [{'id': 'q', 'target': 'timer_create'}],
         'references': [{'target': c} for c in r.CLASSES for _ in range(2)]}
    s = r.classify(d, np.array([-2., -2., -1., -1., 0., 0.]))
    assert s['correct'] == 1 and s['different_pairs_accepted'] == 4
    assert r.classify(d, np.zeros(6))['rows'][0]['predicted'] == 'music_duration'


def test_training_control_shares_old_draws_and_never_uses_evaluation():
    old = [{'anchor_root': c, 'stratum': s, 'target': int(s == 'positive')}
           for c in r.CLASSES for s in ['positive', 'random', 'hard']]
    authored = [{'anchor_root': c, 'target': y} for c in r.CLASSES for y in [0, 1]]
    plans = {'old_replay': old, 'authored_train': authored}
    a, b = [r.training_schedule(plans, arm) for arm in ['replay', 'repair']]
    assert a == r.training_schedule(plans, 'replay')
    assert len(a) == len(b) == 200
    for ca, cb in zip(a, b, strict=True):
        assert len(ca) == len(cb) == 16
        assert all(p == 'old_replay' for p, _, _ in ca)
        assert sum(p == 'old_replay' for p, _, _ in cb) == 8
        assert sum(authored[i]['target'] for p, i, _ in cb if p == 'authored_train') == 4
        # Shared 8 replay draws must be a multiset subset of control's16.
        from collections import Counter
        assert not (Counter((i, reverse) for p, i, reverse in cb if p == 'old_replay') - Counter((i, reverse) for p, i, reverse in ca))


def test_joint_screen_fails_on_regression_even_with_perfect_target():
    broad = {s: {'macro': {'auc': .8, 'negative_acceptance': .2}} for s in ['random', 'hard']}
    records = {a: {'new': {'correct': 24 if a != 'repair' else 36, 'per_class': {c: 12 for c in r.CLASSES}},
                   'broad': copy.deepcopy(broad), 'parameters': 10, 'bytes': 100,
                   'new_positive_losses_by_root': {'music': 0}} for a in r.SPEC['arms']}
    assert all(r.gates(records).values())
    records['repair']['new_positive_losses_by_root']['music'] = 2
    assert not r.gates(records)['hard_positive_preserved']
    records['repair']['broad']['random']['macro']['auc'] = .779
    assert not r.gates(records)['random_auc_preserved']
    records['replay']['new']['correct'] = 31
    assert not r.gates(records)['new_gain_replay']
