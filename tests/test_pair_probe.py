import numpy as np
import pytest

from yus.pair_probe import auc, make_pairs, normalize, pair_features, plan, validate_heads
from yus.benchmark import digest


def test_symmetric_features_and_norm_guard():
    u = normalize(np.array([[1., 2.], [3., 1.]]))
    assert np.array_equal(pair_features(u, [{'anchor': 0, 'reference': 1}]),
                          pair_features(u, [{'anchor': 1, 'reference': 0}]))
    with pytest.raises(ValueError): normalize(np.zeros((1, 2)))


def test_pairs_do_not_use_learned_scores_and_ties_choose_original_row():
    rr = [{'id': str(i), 'category': c} for i, c in enumerate(['a', 'a', 'b', 'b'])]
    u = normalize(np.array([[1., 0.], [1., 0.], [0., 1.], [0., 1.]]))
    pairs = make_pairs(rr, u, [0], [3, 2, 1])
    assert pairs[0]['reference'] == 1 and pairs[1]['reference'] == 2
    with pytest.raises(ValueError): make_pairs(rr, u, [0], [0, 2])


def test_complete_endpoint_and_label_isolation_each_fold():
    rr = [{'id': str(c)+'-'+str(i), 'text': str(c)+' '+str(i), 'category': str(c)}
          for c in range(18) for i in range(10)]
    u = normalize(np.random.default_rng(1).normal(size=(180, 4)))
    folds = plan(rr, u)
    assert len({c for f in folds for c in f['held_labels']}) == 18
    for fold in folds:
        held = set(fold['held_labels'])
        assert all(rr[p['anchor']]['category'] not in held and rr[p['reference']]['category'] not in held
                   for p in fold['pairs']['train'])
        assert all(rr[p['anchor']]['category'] in held and rr[p['reference']]['category'] in held
                   for p in fold['pairs']['test'])
        ep = list(map(set, fold['endpoints'].values()))
        assert sum(map(len, ep)) == len(set.union(*ep)) == 180


def test_auc_ties_get_half_credit():
    assert auc(np.array([1., 0.]), np.array([0., 1.])) == .5
    assert auc(np.array([2.]), np.array([1.])) == 1.


def test_head_schema_rejects_missing_folds_and_nonfinite_weights():
    pp = [{'pairs': {'train': [1, 2]}} for _ in range(3)]
    heads = {'freeze_sha256': digest({}), 'heads': [
        {'fold': i, 'coefficients': [0.]*768, 'intercept': 0., 'classes': [0, 1],
         'n_iter': 2, 'train_pairs': 2, 'control': {'coefficient': 0., 'intercept': 0., 'n_iter': 2}}
        for i in range(3)]}
    validate_heads(heads, {}, pp)
    heads['heads'][0]['coefficients'][0] = float('nan')
    with pytest.raises(ValueError): validate_heads(heads, {}, pp)
    heads['heads'] = heads['heads'][1:]
    with pytest.raises(ValueError): validate_heads(heads, {}, pp)
