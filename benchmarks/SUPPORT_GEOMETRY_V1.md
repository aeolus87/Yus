# Support geometry v1: smaller detector, worse rejection

The fixed normalized, predicted-class shared Ledoit–Wolf distance candidate **fails** this bounded retrospective diagnostic. It does not replace the original cosine gate. No encoder, classifier or default changed, and no further candidate was tried.

## Results

Means over the same three projected-hybrid checkpoints (seeds87/137/2026), synthetic Bitext20known/7unknown task:

- Correct and accepted supported requests: cosine **95.756%**, candidate **95.363%**. Difference **−.393 percentage points**, paired95% interval **[−.876,+.108]**. Every seed declines, but this interval does not establish a supported-answer harm conclusively.
- Unsupported requests incorrectly accepted: **5.939%→20.352%**. Difference **+14.413 points**, paired95% interval **[+12.117,+16.781]**. Every seed worsens.
- Forced-choice classification accuracy stays **99.825%**, as expected with identical classifier predictions. Mean accepted-wrong supported fraction stays **.00835%**; one accepted mistake across the three repeated model evaluations in each method, on different seed/case allocations.
- The frozen exploratory screen requires useful gain in every seed and no unknown-acceptance increase in any seed. Neither condition passes. `diagnostic_promising:false`, `no_promotion:true`.

![Closed diagnostic](results/support-geometry-v1-results.png)

Per-seed useful changes: **−.551,−.050,−.576 points**. Per-seed unknown-acceptance increases: **+14.155,+16.620,+12.465 points**.

The new errors are concentrated. `cancel_order` has159requests: mean false acceptance **0→82.18%**. `track_refund`,233requests: **30.47→56.37%**. `edit_account`,213requests: **5.48→10.80%**. `registration_problems`,193requests: **.86→2.07%**. `change_shipping_address`203, `newsletter_subscription`194 and `set_up_shipping_address`225 retain zero observed false accepts in both methods; zero observed does not establish zero population risk. All per-seed values remain in the source-bound summary.

## What ran

Code/protocol/input freeze committed **6f9916e** before geometry fitting. All geometry and calibration cutoffs committed **fae6eab** before candidate final scoring. There was exactly one candidate against original cosine, across three existing projected-hybrid models. No training, encoder inference, probe change, threshold search, relative background correction, mixtures or residual-score fusion.

Normalize fitting raw384-dimensional features in float64. Compute unnormalized class means in original probe order using fitting labels. Fit shared LedoitWolf(assume_centered=True, store_precision=True, block_size=1000) on the row-weighted within-class residuals. For each query use its unchanged **raw-feature classifier prediction**, then score negative quadratic distance from its normalized feature to that class mean. Calibration/final gold labels never select distance components.

Fitting11,861rows, calibration2,064rows, final3,990known and1,420unknown. Canonical groups3,681known/1,195unknown. Both methods use their independent pooled lower5% ID calibration quantile, accept >=cutoff. Original cosine cutoffs and decisions remain exact. Calibration accepts1,961/2,064 in every baseline and candidate seeds87/2026; candidate seed137 accepts1,966 because of ties. No tie repair or cutoff adjustment.

Shrinkage coefficients **.0114024/.0117749/.0111978**; covariance conditions **1191.67/1106.04/1209.09**; inverse-identity errors below1e-13. No numerical fallback was required. Covariance and precision are saved locally for audit. Strict source seals bind original checkpoints/probes, cached fitting/calibration/final features, rows, cosine predictions and result files.

## Uncertainty and sensitivity

Case intervals use2,000 class-stratified canonical-group paired bootstrap draws, retaining all three fixed models together, seed20261101. They are conditional on these trained weights/cutoffs and the particular task; seeds are not three independent datasets.

Seven-unknown-intent cluster bootstrap gives an OOD-increase interval **[+.918,+34.974]points**. The width reflects how concentrated the failure is; it does not establish robustness to arbitrary unseen intents.

One thousand paired canonical-group calibration resamples, geometry/models/final scores fixed, give 2.5/50/97.5 effect percentiles:

- Useful: **[−1.404,−.368,+.551]points**.
- Unknown acceptance: **[+10.585,+14.237,+16.408]points**.

These are conditional threshold-sampling sensitivity ranges, not fresh population intervals and not geometry-refitting uncertainty. The unknown regression persists through this check.

Removing the304 preflagged supported near matches leaves3,686requests/3,436groups. Useful difference remains **−.371points**, interval **[−.886,+.133]**. Unknown scores are unchanged. Synthetic generator-template independence remains unknown.

## Cost and verification

Inference-required float64 means+precision use **1,241,088bytes** per model. Keeping the audit covariance too makes **2,420,736bytes** of saved numeric geometry. Original fitting features require **18,218,496bytes** as a float32 reference bank. This is array storage accounting, not measured process memory. Existing22,720,916 deployed neural parameters are unchanged; no encoder compression is claimed.

Three paired sessions per seed,64 deterministic calibration requests,10warmups, batch-one CPU, one thread: mean session medians **.609542ms cosine**, **.135722ms candidate**. This shared-host geometry-only microbenchmark includes feature normalization, raw-head argmax and score. It excludes encoder/tokenizer, loading, thresholding and serialization; it cannot establish full-handler serving improvement. The quicker scorer loses badly on rejection.

Recorded fitting/evaluation/timing stage CPU totals **8.084423seconds**, below the one-hour cumulative ceiling. This excludes interpreter/import startup, independent verification, tests, report/plot work and human effort. Per-process resource limits subtract previously recorded stage CPU. All source-bound decisions, score arrays, sensitivities and timing samples are preserved; full numeric features/geometry stay local and raw source requests are not newly redistributed.

Software tests: **50 passed** before freezing. The independent verifier replayed all three fitting geometries exactly and checked calibration quadratics via Cholesky whitening within1.6e-11 before final scoring. Afterward it independently verified all three source-bound final records, unchanged logits/choices, exact baseline decisions, Cholesky candidate scores, metrics, case/intent bootstrap, calibration sensitivity, near-match exclusion and all18 timing records. No numerical mismatch was found. Separate researcher interpretation also rejects the candidate. Details are recorded in [reviews](support-geometry-v1-independent-reviews.json). Roles share the host/filesystem with separate conversational contexts; there was no independent retraining.

## What we learned

The hunch that this particular cheap class-aware geometry would fix rejection was wrong on this task. A compact global shape can plausibly admit unsupported regions that local example matching excludes, but this run does not identify that mechanism. Normalization, class conditioning and distance metric changed together. The result does not rule out every Mahalanobis, ellipsoid, multimodal or residual method.

All final cohorts and unknown labels were already inspected. This is a negative retrospective diagnostic, not fresh confirmation. Do not optimize around `cancel_order`, remove difficult labels or search more settings on this test. A future proposal needs development-only intent holdouts and separately reserved final intent groups before choosing another detector. The declared candidate is closed and the original gate remains in place.

[Protocol](SUPPORT_GEOMETRY_V1_BRIEF.md), [input/code freeze](models/support-geometry-v1-freeze.json), [geometry/calibration seal](models/support-geometry-v1-calibration-freeze.json), [summary](results/support-geometry-v1-summary.json), [source-bound decisions](results/support-geometry-v1/), [timing samples](results/support-geometry-v1-timing.json), [implementation](../src/yus/support_geometry.py), [plot reproducer](../scripts/plot_support_geometry_v1.py).

Reproduction requires local hash-bound projector-v1 source caches and a clean diagnostic output directory: `uv run python -m yus.support_geometry fit`, independently audit/seal geometry and calibration, then `evaluate`, then `timing`. Each stage checks the frozen code/input bindings; existing artifacts are not overwritten. Do not rerun `freeze` to legitimize changes to this closed experiment.
