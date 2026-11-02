import numpy as np
import pytest
from yus.reliability_probe import calibrate, counts, features, fit_head


def row(valid, supported=True, margin=.1):
    return {'winner_valid': valid, 'supported': supported, 'margin': margin}


def test_selected_winner_validity_is_not_request_support():
    m = counts([row(True), row(False), row(False, False)], [1., 1., 1.], 1.)
    assert m['correct_accepted'] == 1 and m['wrong_supported_accepted'] == 1
    assert m['unsupported_accepted'] == 1 and m['forced_correct'] == 1


def test_equal_scores_cannot_be_split_and_reject_all_is_represented():
    r = [row(True)] * 20 + [row(False, False)] * 20
    result = calibrate(r, [1.] * 40)
    assert not result['feasible']
    assert len(result['frontier']) == 2
    assert result['best_safe_diagnostic']['metrics']['correct_accepted'] == 0


def test_lowest_feasible_cut_is_selected_with_exact_integer_budgets():
    r = [row(True)] * 20 + [row(False, False)] * 20
    scores = [1.] * 17 + [.2] * 3 + [.5] + [.1] * 19
    result = calibrate(r, scores)
    assert result['feasible'] and result['selected']['cut'] == .2
    assert result['selected']['metrics']['unsupported_accepted'] == 1
    assert result['selected']['metrics']['correct_accepted'] == 20


def test_original_picker_ties_always_abstain_even_at_accepting_head_score():
    m = counts([row(True, margin=1e-7), row(False, False, margin=0.)], [10., 10.], -10.)
    assert m['correct_accepted'] == m['unsupported_accepted'] == 0


def test_nonfinite_scores_fail_closed():
    with pytest.raises(ValueError): calibrate([row(True)], [float('nan')])
    with pytest.raises(ValueError): counts([row(True)], [], 0.)


def test_feature_contract_and_folded_standardization_match():
    q = np.zeros(384); q[0] = 1
    a = np.zeros(384); a[1] = 1
    f = features(q, a, .4, .1)
    assert f.shape == (770,) and f[0] == f[1] == 1 and f[-2] == .4
    rng = np.random.default_rng(87)
    x = rng.normal(size=(30, 6)) + np.arange(6) * 10
    y = np.array([0, 1] * 15)
    w, b, audit = fit_head(x, y)
    assert len(w) == 6 and np.isfinite(b) and audit['folding_max_abs_error'] < 1e-9
    with pytest.raises(ValueError): fit_head(x, np.ones(30))
