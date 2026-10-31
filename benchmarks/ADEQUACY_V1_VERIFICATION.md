# Independent verification gates for adequacy v1

The original training brief and implementation remain frozen at `61d126d`. This appendix defines finalization checks before any calibration or final outcomes are opened; it does not change objectives, sampling, data boundaries, learning-rate search or model-selection rules.

The pre-outcome text-integrity audit flags one BANKING and seven CLINC in-scope lockbox requests at binary character-trigram cosine >= .98 to a fitting request, plus a few selection/calibration requests. This is a heuristic flag, not certified semantic duplication. Preserve the frozen partitions and primary targets. A separately reported sensitivity analysis excludes these predetermined lockbox IDs from the paired effect; it must not replace the primary result or choose a winner. The text-audit artifact is hash-bound before calibration/final evaluation. OOS lockbox flags are zero under this heuristic.

The independent verifier reviewed development-only training and required separate encoder-gradient smoke checks and enforcement of the committed manifest. Root implemented these before training. The verifier independently confirmed readiness for development-only execution. The independent researcher reviewed only development trajectories and emphasized the noisy one-seed LR screen, distinct loss scales, active clipping, bounded exposure and separation of probe/native-head conclusions. Neither role can certify absence of public-pretraining exposure.

## Metadata repair

The initial lexical helper fitted its declared C grid but failed exporting metadata because scikit-learn vocabulary indices include NumPy integers. Preserve that failed attempt under `benchmarks/runs/adequacy-v1-lexical-failed-metadata/` and its log. The separate `adequacy_support.py` helper converts indices to Python integers for both export and reconstruction hashing, without changing vectorizer/SVC parameters or selection rules. It also records numeric weight hashes, source digests, warnings and implementation hashes.

Successful lexical artifacts require a replay record: rebuild vocabulary/IDF from fitting rows, reload safe numeric weights and reproduce fitting and selection decision scores within absolute 1e-8, with identical argmax decisions. The independent verifier agreed that this serialization repair preserves the intended comparison. The frozen neural implementation is unchanged. Any selected nonconverged lexical candidate remains explicitly flagged; it is not represented as a clean converged baseline.

## Before calibration

All tasks and seeds must finish before `choices-sealed.json` exists. `adequacy_selection_audit.py` independently recomputes eligible probe C, screen LR, common step and challenger, including ties, using complete source-bound selection decisions, encoder/head hashes and trajectory budgets. Missing or inconsistent records block sealing. Successful lexical replay artifacts are required and hash-bound. Finalization code and this appendix are included in the evaluation seal. No final label or calibration score chooses a model.

## Before final inference

Calibrate every preregistered selected/baseline/endpoint job on its separate in-scope calibration partition using unit-normalized copies of raw vectors. Preserve raw vectors for classification. Seal all calibration thresholds, source-row digests, score arrays and job hashes before final inference. OOS labels remain unused in calibration. Lexical final evaluation cannot start before the neural final stage completes.

## Replay and audit

Every evaluated neural job is reloaded from safe tensors. Reconstruct fitting and calibration raw vectors within absolute **1e-5**, calibration and final cosine scores within **1e-5**, and all-class raw logits within **1e-4**. Final labels and rejection decisions must match exactly. Raw-feature tolerance is declared here before opening outcomes; it accommodates float32 numerical replay and does not select thresholds or models.

Verify source-bound IDs, text and group hashes, gold labels, complete coverage, class order, score shapes, calibration quantile derivation and every reported accuracy/acceptance count. Lexical final inference also exports all-class scores, reconstructs and replays them at absolute 1e-8, and has source-bound independent score/argmax/count checks.

Timing must contain every task/objective/seed/session and the same paired calibration requests. Validate per-request times as finite positive values and recompute median/p95 from those samples. Check referenced job task/seed/objective and selected checkpoint. Fresh child parameter counts verify the unchanged architecture/head shape criterion. RSS and MPS views remain separate, with no claim of peak GPU memory.

The independent verifier reviewed the finalization code and found the earlier blockers addressed, conditional on successful selection audit, sealed choices/calibration artifacts and final replay. Post-result independent verification is still required; code review alone is not an empirical pass. The researcher does not grade its own recommendation, and the verifier does not choose a preferred outcome.
