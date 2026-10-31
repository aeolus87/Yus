import numpy as np
import pytest
from yus.support_geometry import distance_scores, fit_geometry, unit
from yus import support_geometry as sg


def test_distance_uses_raw_classifier_choice_not_gold_or_nearest_center():
    x = np.array([[3., 4.]])
    head = {'coefficients': [[0., 0.], [0., 0.]], 'intercept': [0., 1.]}
    geometry = {'means': np.array([[.6, .8], [-.6, -.8]]), 'precision': np.eye(2)}
    assert np.allclose(distance_scores(x, head, geometry), [-4.])


def test_shrinkage_is_positive_with_collinear_features_and_class_order_preserved():
    x = np.array([[1., 0., 0.], [1., .1, 0.], [0., 1., 0.], [.1, 1., 0.]])
    geometry, cov, info = fit_geometry(x, ['a', 'a', 'b', 'b'], ['b', 'a'])
    assert np.allclose(geometry['means'][0], unit(x[2:]).mean(axis=0))
    assert np.all(np.linalg.eigvalsh(cov) > 0)
    assert info['inverse_max_error'] < 1e-6
    # Independent whitening checks the quadratic form.
    head = {'coefficients': [[0., 0., 0.], [0., 0., 0.]], 'intercept': [1., 0.]}
    delta = unit(x) - geometry['means'][0]
    white = np.linalg.solve(np.linalg.cholesky(cov), delta.T).T
    assert np.allclose(distance_scores(x, head, geometry), -(white**2).sum(axis=1))


def test_invalid_norms_stop_without_fallback():
    for x in [np.zeros((1, 3)), np.array([[np.nan, 0., 1.]])]:
        with pytest.raises(ValueError): unit(x)


def test_truncated_seal_stops_before_partial_final_scoring(monkeypatch):
    frozen = {'bindings': {'jobs': [{'job': {'id': str(i)}} for i in range(3)]}}
    monkeypatch.setattr(sg, 'read', lambda _: {'freeze_sha256': sg.digest(frozen),
                                            'records': [{'job_id': '0'}, {'job_id': '1'}]})
    with pytest.raises(ValueError, match='coverage'): sg.fit_seal(frozen)
