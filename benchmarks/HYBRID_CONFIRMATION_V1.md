# Hybrid confirmation v1: classification improves, full upgrade gate fails

The fixed hybrid recipe recurs on a new project-level task: HWU64 clean accuracy rises from 90.489% to 91.326% across three paired runs. However, the fraction of supported requests both answered correctly and accepted falls from 87.515% to 87.268%. The complete frozen upgrade criteria therefore fail. No model is promoted and compression is deferred until the rejection tradeoff is addressed.

This is evidence about separately trained fixed-label English intent classifiers. It does not confirm the already inspected BANKING/CLINC accuracy gains on fresh cases, transfer their checkpoints to new labels, or demonstrate general decision capability.

## Frozen experiment and provenance

[Protocol](HYBRID_CONFIRMATION_V1_BRIEF.md), [data manifest](hybrid-confirmation-v1-data-manifest.json), [freeze](models/hybrid-confirmation-v1-freeze.json), [model choices](models/hybrid-confirmation-v1-choice-freeze.json), [calibration seal](models/hybrid-confirmation-v1-calibration-freeze.json).

Protocol/code/data committed at 74db1a7 before training; all six model choices committed 355da21 before calibration; all six thresholds committed de178b0 before final evaluation. No frozen implementation changed after outcomes. The original adequacy CE challenger and its failed result remain unchanged.

HWU64 source: [distributed processed split](https://github.com/jianguoz/Few-Shot-Intent-Detection/tree/fa9553312b1dba54b1be0aae2d30b13171f898e5/Datasets/HWU64), with attribution to Liu et al., [original NLU-Evaluation-Data](https://github.com/xliuhw/NLU-Evaluation-Data/tree/f6071b496b17d71e6eb43f543af0707f4ff30557), CC BY 4.0. Do not describe this as an exact original-author benchmark protocol. Public pretraining exposure is unknown.

Fit 8,954 rows, selection 527, calibration 549, clean test 1,076. Canonical groups remain disjoint across partitions; there are 8,951 fitting groups and 490 selection groups. All 64 classes occur in fit, selection and test. Global calibration lacks `iot_hue_lighton`; no classwise rejection-retention claim. A preflight stopped on this coverage condition before training; it was documented and relaxed before the freeze without repairing the split.

Six original-pretrained MiniLM models, SupCon versus CE+.1SupCon, paired seeds 87/137/2026. Fixed 1,600 updates and encoder LR 2e-5 for both, no LR/checkpoint search. Same fit-only warm head, balanced32-message batch and raw-feature logistic probe/C grid. Only probe C uses selection labels. Rejection thresholds use separate ID calibration only. Every threshold accepts 522/549 calibration requests. No HWU64 OOS set exists.

The deployed HWU reader has 22,713,216 parameters and the 64-class linear head 24,640: **22,737,856 total**. This is a separate HWU checkpoint family, not an extra capability added to the BANKING/CLINC checkpoints. Familiarity references and runtime buffers are not model parameters.

## Clean-test results

SupCon correct counts by seed 87/137/2026:977,970,974 of 1,076. Hybrid:981,985,982. Mean accuracy 90.489467% versus 91.325898%; mean gain **+0.836431 percentage points**. Paired seed gains +0.371747,+1.394052,+0.743494 points.

Class/canonical-group paired bootstrap 95% interval: **[+0.030979,+1.703841] points**, 2,000 resamples, seed 20261101, all three paired seeds carried together. Lower bound is only just above zero. This describes case uncertainty conditional on these trained seeds, not precise training-randomness or task-population uncertainty.

The clean-accuracy gates pass: gain >= .75 point, all seed gains positive, interval above zero. The useful-answer gate fails: correctly accepted supported fraction **87.515489%→87.267658%**, down 0.247831 point. Across the three repeated runs, correct-and-accepted counts are 942/941/942 for SupCon and 941/940/936 for hybrid. These are repeated evaluations of 1,076 cases, not 3,228 independent requests. Supported acceptance also falls from 94.547708% to 93.587361%.

Conclusion: narrow classification benefit on one new public English intent task, but no complete upgrade under the declared rules. The result does not justify default promotion or beginning a compression claim from an allegedly fully validated teacher.

## Secondary typo diagnostic

One deterministic internal adjacent-letter transposition per eligible request;1072 of 1,076 copies changed, four remained unchanged. Same clean cases and inherited labels, with no independent human semantic review.

Mean typo accuracy **73.420074%→75.526642%**. Fraction clean-correct but typo-wrong 18.556382%→16.976456%. Hybrid is better under this narrow corruption, but typo accuracy remains weak. These dependent variants are not additional independent confirmation samples and do not represent natural typo prevalence.

## Additional CLINC rejection evidence

A separately frozen supplement uses 200 canonical-distinct requests from the pinned authors' `oos_train` and `oos_val` splits, previously unused by these checkpoints according to inspected records. Independent researcher scanned 814 benchmark/research files and Git references; no prior scoring found. This does not prove absence in deleted/external/undocumented execution or public pretraining. Zero exact overlaps with original CLINC train/val/test/oos_test; near-duplicate independence is unresolved.

Same previously selected SupCon/hybrid checkpoints, allthree seeds, original probes/reference banks/thresholds; no recalibration. Mean unsupported false acceptance **7.833333%→4.833333%**. SupCon counts 17/15/15 of 200; hybrid 8/10/11. Paired difference −3.000 points, 95% interval[−5.833333,−0.500000]. Source subsets: oos_train 7.666667%→5.333333%; oos_val 8.000000%→4.333333%.

This supports lower false acceptance on these additional same-dataset requests. There is no new ID cohort in this supplement, so it cannot independently establish the rejection/coverage tradeoff or broad OOS safety. No multiplicity-adjusted confirmation is claimed.

[Rejection freeze](models/hybrid-rejection-v1-freeze.json), [manifest](hybrid-rejection-v1-data-manifest.json), [summary](results/hybrid-rejection-v1-summary.json), [per-case results](results/hybrid-rejection-v1/).

## Existing-checkpoint speed supplement

Both arms remeasured together on Apple M4/MPS, batch one, same handler including tokenization/classifier/nearest-reference search, 128 fixed calibration requests, 10 warmups, 3 randomized paired sessions × 3 seeds × 2 tasks. Thirty-six session records and 12 fresh-process memory children. No concurrent model work or substantial CPU jobs during timing.

BANKING mean session median: SupCon 4.499199 ms, hybrid 4.541535 ms, ratio 1.009410. CLINC: 5.748762 ms versus 5.915039 ms, ratio 1.028924. Both satisfy the separately frozen 1.05 local gate. This is warmed local serving cost for existing BANKING/CLINC checkpoints, not HWU64 latency, production throughput or statistical equivalence. RSS high-water and MPS tensor/driver snapshots overlap and must not be summed; snapshots are not peak GPU memory.

[Timing freeze](models/hybrid-timing-v1-freeze.json), [summary](results/hybrid-timing-v1-summary.json), [raw session/memory records](results/hybrid-timing-v1/).

## Verification, cost and artifacts

Root reloaded all six HWU models and replayed full fitting/calibration/clean+typo raw features, logits/cosines and decisions: raw/cosine atol 1e-5, logits atol 1e-4. All pass. The OOS supplement likewise replayed all six models and full 200-request cohorts.

Independent verifier checked all six HWU development records, source/choice/hash/C-selection/convergence bindings before calibration; independently recomputed calibration cosines/thresholds before final. After final it recomputed all metrics, argmax/gates, normalized cosines and paired bootstrap. Separate direct-backbone/manual-pooling inference on 10 requests for each seed 87 objective matched saved logits exactly. It independently audited OOS source vectors/subsets/thresholds/bootstrap and all 36 timing/12 memory records. No independent retraining. Research and verifier are separate read-only reasoning contexts sharing this host/filesystem, not separate machines.

Main training 9,600 updates, 80 declared smoke updates. Optimizer 472.828824 seconds; sum of trajectory intervals 510.033065 seconds includes probes/encoding but excludes initial fitting, smoke, calibration, final, verification and timing. These are machine execution measurements, not human effort or full workflow elapsed time.

[HWU summary](results/hybrid-confirmation-v1-summary.json), [per-case scores provenance/decisions and training histories](results/hybrid-confirmation-v1/), [cost/environment](results/hybrid-confirmation-v1-cost.json), [independent audit record](hybrid-v1-independent-reviews.json). Numeric arrays and trained weights remain local under benchmarks/runs, hash-bound in archived results; full weights are not pushed to GitHub.

For a fresh local reproduction of the HWU stages, with the models extra installed and the frozen code/data sources available: `uv run python scripts/prepare_hybrid_confirmation_v1.py`, then `uv run python -m yus.hybrid_confirmation train`, followed by `calibrate` and `evaluate`. The post-result bootstrap helper reconstructs partitions in a temporary directory and compares the already committed manifest before installing local data. It leaves the frozen experiment implementation unchanged; its direct `prepare` stage refuses the manifest already present in a fresh checkout. Use the helper’s `--check-only` option to verify reconstruction without replacing existing local data. Stages refuse existing output directories. Replaying existing-checkpoint timing/OOS requires the separately saved adequacy checkpoints, references and seals.

## Next target

The next research priority is the rejection tradeoff and typo sensitivity. This experiment provides no evidence that fewer layers can preserve useful answers. Plan any revised rejection comparison using development-only data, then freeze evaluation on additional untouched requests/tasks. Do not tune against these now-inspected HWU/OOS outcomes and call the rerun confirmation. Keep classifier accuracy, accepted-correct coverage and unsupported false acceptance separate. No threshold change was made from these outcomes.
