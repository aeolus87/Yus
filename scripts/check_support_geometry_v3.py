"""Research algebra checks only; no request scoring, training or benchmark."""
import json
from pathlib import Path

import numpy as np


def main():
    root = Path(__file__).resolve().parents[1]
    path = root / 'benchmarks/runs/projector-v1/direct_hybrid-87/probe.json'
    probe = json.loads(path.read_text())
    w = np.asarray(probe['coefficients'], dtype=np.float64)
    wc = w - w.mean(axis=0, keepdims=True)
    _, singular, vh = np.linalg.svd(wc, full_matrices=True)
    tol = max(wc.shape) * np.finfo(np.float64).eps * singular[0]
    rank = int((singular > tol).sum())
    delta = vh[rank]
    change = w @ delta
    relative_error = float(np.max(np.abs(change - change.mean())))
    assert rank <= len(w) - 1
    assert relative_error < 1e-10

    # A residual orthogonal to row zero can still change row one's logit.
    toy_w = np.asarray([[1., 0.], [0., 1.]])
    toy_delta = np.asarray([0., 1.])
    toy_change = toy_w @ toy_delta
    assert toy_change.tolist() == [0., 1.]
    # Higher scores mean support; reject if score < 0. A sum threshold
    # at zero can accept although OR of the two rejection flags rejects.
    assert -10 + 12 > 0
    # Orthogonal coordinate axes do not imply independent random variables:
    # samples (t,t) have perfectly correlated coordinates.
    t = np.arange(1., 6.)
    corr = float(np.corrcoef(t, t)[0, 1])
    assert abs(corr - 1) < 1e-12
    result = {
        'scope': 'Algebra and storage arithmetic, not evidence of detector accuracy',
        'probe': str(path.relative_to(root)),
        'shape': list(w.shape), 'svd_tolerance': tol,
        'centered_classifier_rank': rank,
        'relative_logit_nullspace_dimensions': int(w.shape[1] - rank),
        'null_direction_relative_logit_max_error': relative_error,
        'predicted_row_orthogonality_counterexample_logit_change': toy_change.tolist(),
        'orthogonal_coordinates_can_have_correlation': corr,
        'sum_vs_or_of_rejection_flags_counterexample': {
            'higher_means': 'supported', 'components': [-10, 12], 'sum': 2,
            'component_reject_below': 0, 'or_of_rejections': True,
            'sum_reject_below': 0, 'sum_rejects': False,
        },
        'float32_geometry_bytes_20_classes_384_dims': {
            'one_shared_dense_precision_plus_class_means': (384**2 + 20*384)*4,
            'two_shared_dense_precisions_plus_class_and_global_means': (2*384**2 + 21*384)*4,
            'fit_reference_bank_11861_rows': 11861*384*4,
        },
    }
    print(json.dumps(result, indent=2))


if __name__ == '__main__':
    main()
