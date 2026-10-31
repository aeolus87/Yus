# Two-score gate diagnostic: margin alone fails the joint goal

Raw top-two-logit margin is not a suitable standalone replacement for the current cosine gate in this diagnostic. Supported-input error ranking improves, but CLINC unsupported false acceptance rises to approximately 25%. Keep the current gate and stop the two-score experiment. No checkpoint, classifier head, default CLI or original threshold was changed.

These are retrospective results on already inspected public cohorts, not new confirmation or a newly improved model. All reported means retain the three paired trained seeds; repeated seed evaluations do not multiply the number of independent requests.

## Frozen scope

[Brief](GATE_DIAGNOSTIC_V1_BRIEF.md), [source/code freeze](models/gate-diagnostic-v1-freeze.json) committed be07c07 before calculation. All nine calibration threshold pairs committed 14d4e7d before applying the new gate. Exactly two scores, no training, encoder inference, score search, temperature, fusion or extra candidate.

Nine unchanged selected hybrid checkpoints: BANKING77/CLINC150/HWU64 × seeds 87/137/2026. Sixty-six original source files are hash-bound, including model identity, raw calibration features, final all-class logits/cosines, case partitions and original completion records. Every original result is checked against its prior completion/summary digest. Embedded calibration records must equal their original seals.

Cosine recomputes the original calibration nearest-fitting-example scores (absolute tolerance 1e-5) and reproduces the old cutoff and decisions exactly. Margin is the largest minus second-largest raw deployed-probe logit. Both use calibration-only lower 0.05 quantile and accept score>=threshold. Margin cutoffs derive from the same original ID calibration rows. No test/OOS label chooses a threshold. These calibration partitions themselves have been inspected historically.

## Useful answers on supported requests

A useful answer means correct AND accepted, divided by all supported requests. Mean cosine→margin and paired difference in percentage points:

- BANKING77, 1,527 requests: 89.107%→89.216%; **+0.109**, 95% interval[−0.765,+1.113]. Seed effects+0.065,+0.524,−0.262.
- CLINC150, 4,500 requests: 92.570%→92.726%; **+0.156**,interval[−0.326,+0.593]. Seed effects+0.489,−0.356,+0.333.
- HWU64 clean, 1,076 requests: 87.268%→88.011%; **+0.743**,interval[−0.341,+1.829]. Seed effects+0.279,+0.651,+1.301.

Every clean useful-answer interval includes zero. There is task/seed heterogeneity; no task-specific score winner is selected. Classification accuracy remains exactly unchanged: 92.076%,96.563%,91.326% respectively. This run changes which answers pass the gate, not which label the classifier chooses.

Clean mean conditional error among accepted requests decreases: BANKING 6.051%→5.741%, CLINC 1.961%→1.200%, HWU 6.753%→5.706%. Mean AURC also decreases on all three clean cohorts, supporting a narrow error-ranking benefit. These supported-input statistics do not establish unknown-input recognition.

![Supported-input risk–coverage curves](results/gate-diagnostic-v1-risk-coverage.png)

The figure recomputes full rank curves from source-bound per-case scores, averages the paired seeds and uses source-ID tie breaks. Dots show mean calibrated operating points. Ranking curves and matched-coverage comparisons are descriptive; no rank-derived threshold replaces the frozen calibration cutoff.

## Unsupported requests: the decisive regression

CLINC original 1,000 OOS requests: **6.767%→24.733% wrongly accepted**, increase 17.967 points, paired 95% interval[15.733,20.033]. Per-seed accepted counts: 55/72/76→254/235/253.

CLINC supplemental 200 OOS requests: **4.833%→24.833% wrongly accepted**, increase 20.000 points, interval[14.833,25.500]. Counts: 8/10/11→51/50/48.

All seed effects worsen on both cohorts. The two OOS sets are reported separately and were both inspected before this run. They are not pooled as independent confirmation. HWU and BANKING have no OOS cohort in this comparison, so no corresponding rejection claim is made.

![Unsupported false acceptance](results/gate-diagnostic-v1-ood.png)

The result illustrates a correctness/support tradeoff: a classifier can have a clear preference among its available labels even when none is supported. It does not establish a causal mechanism, prove all confidence scores fail, rule out inexpensive fusion, or make cosine universally superior.

## Typo diagnostic

On 1,076 dependent HWU typo copies, useful fraction improves 67.410%→70.136%, +2.726points, paired interval[1.394,4.213]. However, accepted-wrong fraction also rises 11.400%→14.157%, and error conditional on acceptance rises 14.455%→16.782%. Coverage rises 78.810%→84.294%. Thus accepting more correct typo requests comes with more accepted mistakes; it is not an unqualified robustness improvement. Raw typo classification accuracy stays 75.527%.

Typos inherit clean labels without independent semantic review; 1,072 copies changed and four stayed unchanged. Effect resampling uses clean parent groups. Copies are separate diagnostics, not additional independent confirmation cases.

## Uncertainty and calibration sensitivity

Class/canonical-group paired bootstrap 2,000 resamples, seed 20261101, carrying all three paired seeds. Case intervals are conditional on trained models and fixed calibrated thresholds. They do not quantify training-randomness or new-task uncertainty.

Separately, 1,000 paired canonical-group calibration resamples, seed 20261106, recompute both thresholds while holding all inspected evaluation scores fixed. Across-seed mean effect 2.5/50/97.5 percentiles, in points:

- BANKING useful answers:[−1.180,+0.055,+1.157].
- CLINC useful answers:[−0.667,+0.126,+0.963].
- HWU clean useful answers:[−0.992,+0.774,+2.324].
- HWU typo useful answers:[−0.434,+2.680,+5.515].
- Original CLINC false acceptance:[+14.831,+18.033,+22.470].
- Supplemental CLINC false acceptance:[+15.667,+19.333,+23.504].

These are conditional threshold-sampling sensitivity percentiles, not fresh population confidence intervals or tuned replacement thresholds. The large OOS regression persists across this sensitivity exercise.

## Independent verification and artifacts

The verifier checked the frozen code/provenance before calculation, then independently recomputed all nine calibration score/cutoff pairs. After evaluation it checked all 18 source-bound cohort records, unchanged class predictions, original cosine decisions, margin gates, metric counts, risk curves, paired case intervals and 1,000-draw calibration sensitivities. No new model inference or independent retraining was needed. The researcher independently interpreted the result using the declared stopping rule. These are separate read-only reasoning contexts on the same host/filesystem, not separate machines.

44software tests pass, including negative/tied/two-class margin cases and the separation of descriptive rank tie-breaking from threshold acceptance. Figures were visually inspected. No training, serving-time or process-memory improvement is claimed by cached-array scoring.

[Summary](results/gate-diagnostic-v1-summary.json), [all 18 per-case cohort records](results/gate-diagnostic-v1/), [threshold seal](models/gate-diagnostic-v1-threshold-freeze.json), [independent reviews](gate-diagnostic-v1-independent-reviews.json), [plot reproducer](../scripts/plot_gate_diagnostic_v1.py). Existing model/data attribution remains in the original benchmark reports. No new source dataset was downloaded.

Reproduce in a checkout with the original local checkpoint/array caches available: `uv run python -m yus.gate_diagnostic calibrate`, then `evaluate`, using a clean local output directory. The committed source freeze is checked; original model weights remain local. The initial `prepare` command creates a new freeze and refuses an already existing committed freeze, so it is for intentional new diagnostic setup, not replay of this completed experiment.

## Decision

Close this two-score branch with a negative joint result. Retain cosine and do not add a third score after seeing these outcomes. The scoped conclusion is that this raw-margin-only candidate trades small supported gains for a large CLINC OOS regression.

The researcher's next proposed direction is a future, separately frozen four-arm direct/projected SupCon × hybrid training ablation, keeping the cosine detector procedure fixed and reserving new task-relative ID/OOS evidence before outcomes. No projector, DCL, PQ or score fusion experiment was launched here. A future study must justify practical tolerances prospectively and report useful-answer/OOS/runtime outcomes together.
