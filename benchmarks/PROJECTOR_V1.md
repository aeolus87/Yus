# Projector v1: useful coverage improves, unknown rejection worsens

The training-only projector improves accepted-correct coverage on this synthetic task, but the complete frozen upgrade criteria fail. Projected hybrid accepts more correct supported requests and also more unsupported requests. Keep the existing default unchanged; no promotion or compression follows.

The result is scoped to Bitext's synthetic, expert-curated customer-support source with 20 known and 7 held-out labels. It is not natural-user confirmation, general-purpose accuracy, or evidence that Yus beats a general decision model.

## Frozen design and source history

[Protocol](PROJECTOR_V1_BRIEF.md), [code/data freeze](models/projector-v1-freeze.json), [data manifest](projector-v1-data-manifest.json), [preflight decisions](projector-v1-preflight-decisions.json).

Code/protocol/data frozen in 511897b before training; all 12 model/probe choices sealed 8944494 before calibration; all 12 thresholds sealed 7deb0e9 before final inference. No frozen implementation changed after outcomes. All four arms receive three paired seeds 87/137/2026 and 1,600 updates each, 19,200 main updates plus 80 declared smoke updates. No encoder learning-rate/checkpoint search, DCL, margin gate, score fusion or compression.

MASSIVE was rejected on data-only feasibility checks before fitting: historical exact-text exclusions left missing known classes and no retained test cases for two fixed unknown labels. 247/276 retained unknown examples came from two intents. StackOverflow20 was considered but no sufficiently authoritative dataset license was established during the bounded review. Neither produced training outcomes.

The fallback [Bitext author source](https://huggingface.co/datasets/bitext/Bitext-customer-support-llm-chatbot-training-dataset/tree/430d1a89bd93bd1fa23c16f29dd53e73f0087443) declares CDLA-Sharing-1.0. The pinned CSV SHA256 is 6f81102b0100b97b8468eb04368033a23206bf1fde9d53500d5806ec1001a434. Only instruction text is input; responses, flags and category fields are excluded. No raw source text/response dataset is pushed. The source uses synthetic generation and expert curation; latent template-family independence is unknown.

Hash-selected 20 known/7 unknown intents, with canonical text group splits 60/10/10/20 for fitting/selection/calibration/test. All unknown non-test examples are unused. Counts: 11,861 fit, 1,992 selection, 2,064 calibration, 3,990 known test, 1,420 unknown test. All required labels have coverage. Known and unknown test comprise 3,681 and 1,195 canonical groups respectively, not that many independent template families. Token-length audit reports no truncation under the frozen 256-token limit; maximum length 43 including the instruction prefix.

## The four arms

Each starts from the exact same original pretrained MiniLM tensor fingerprint. Direct SupCon and direct hybrid put contrastive loss on normalized raw pooled h. Projected arms put it on normalized g(h), where g is biased 384→384→128 with ReLU and 197,120 training-only parameters. Hybrid retains raw-h CE+.1SupCon. Same batches, paired dropout streams, fixed optimizer settings and raw-h logistic probes; only probe C uses selection labels.

Serving exports discard the projector and temporary training head. Classification and cosine rejection use preprojection h. The final 20-label reader has **22,720,916 deployed parameters**, identical tensor names/shapes across arms. This is not a model-compression result. The extra projector changes training capacity, computation and global clipping behavior, so results cannot prove a geometric mechanism by themselves.

Mean results across the three seeds:

- Direct SupCon: accuracy 99.774%, accepted-correct 94.586%, unknown false acceptance 6.080%.
- Projected SupCon: accuracy 99.783%, accepted-correct 95.196%, unknown false acceptance 5.258%.
- Direct hybrid: accuracy 99.808%, accepted-correct 95.121%, unknown false acceptance 4.507%.
- Projected hybrid: accuracy 99.825%, accepted-correct 95.756%, unknown false acceptance 5.939%.

Accepted-correct means correct AND accepted divided by all supported requests. It is distinct from accuracy before rejection. Very high classification accuracy on this synthetic source must not be presented as general Yus accuracy. These are separately trained 20-class checkpoints, not an expanded shared label inventory.

![Four-arm results and primary paired intervals](results/projector-v1-results.png)

## Primary comparison and frozen failure

Intervals use 2,000 class/canonical-group paired bootstrap resamples, seed 20261101, retaining all three paired seeds. They condition on these trained models and sampled source cases, not independent latent templates or a distribution of new training runs.

Primary is projected hybrid minus direct hybrid:

- Useful accepted-correct gain ** +0.634921 percentage points**, paired 95% interval **[+0.200744,+1.011120]**. All seed gains positive: +0.576441,+0.601504,+0.726817points. The >= .5 point target and positive lower bound pass.
- Classification gain +0.016708 point, interval[−0.050713,+0.084135]. The lower bound remains above the allowed −.5 point loss, so accuracy noninferiority passes. This is little change at an already near-ceiling classification score.
- Unknown false acceptance increases ** +1.431925 points**, interval **[+0.287104,+2.549489]**. Seed increases: +0.704225,+0.845070,+2.746479points. The frozen requirement was an upper bound <= +2 points; it fails. Although the pooled point estimate is below 2, the bound does not establish that tolerance. The positive case-interval lower bound also supports an increase conditional on these models/cases.

Six of seven calculated numerical gates pass; the unknown noninferiority gate fails. The separate shared-host timing limitation below also prevents interpreting this as a clean serving-equivalence result. No secondary finding replaces the primary failure, and no threshold was revised from the final results.

## Factorial controls and unknown-intent concentration

Projected SupCon improves useful coverage by approximately +.610 points. The useful-answer interaction, difference(projected−direct hybrid) minus difference(projected−direct SupCon), is only ** +.025063 points**, interval[−.437104,+.466089]. This does not show a special hybrid benefit or prove reduced CE/contrastive conflict.

OOD interaction is +2.253521 points, interval[+.964995,+3.790530]: projection's rejection effect differs by objective in this bounded study. That is not a mechanism proof or permission to promote the secondary SupCon arm.

Primary unknown false acceptance is concentrated:

- track_refund, 233 requests: 27.039%→30.472%.
- edit_account, 213 requests: 0%→5.477%.
- registration_problems, 193 requests: .518%→.864%.
- cancel_order 159, change_shipping_address 203, newsletter_subscription 194, set_up_shipping_address 225: zero observed false accepts in both primary arms. Zero observed does not mean zero population risk.

Seven-intent cluster-bootstrap interval for the primary OOD increase is[+.046977,+3.011264]points. Request-level intervals cannot establish robustness to arbitrary other unknown intents. Per-intent counts and scores remain in the summary.

## Prespecified sensitivity checks

Text-only binary character-trigram cosine>=.95 flagged 304 known test requests against fit/selection/calibration before training, and 0 unknown requests. Excluding those flagged known cases leaves 3,686 requests/3,436 canonical groups and a useful gain **+.669199 points**, interval[+.187917,+1.085121]. The gain is not explained solely by this flag set. Unknown results are unchanged. This text-similarity audit does not establish independence of latent generator templates.

One thousand paired canonical-group calibration resamples, keeping trained models and final cases fixed, give useful-effect 2.5/50/97.5 percentiles **[−.158939,+.547201,+1.420844]points**; unknown-effect percentiles **[−.258216,+.962441,+2.652582]points**. These conditional threshold-sampling sensitivity ranges span different signs. They are not fresh population confidence intervals, recalibration proposals or a rescue of the frozen result.

## Exported serving measurements and limitations

Primary arms measured in 9 randomized paired sessions (18 model-session records), three seeds, 128 fixed calibration requests/session, 10 warmups, batch one, one CPU thread. Full handler includes tokenizer, encoder, raw probe and original normalized-h nearest-reference cosine gate. Six fresh children record startup and process/device memory separately.

Mean session medians: direct hybrid 4.796319 ms, projected hybrid 4.545391 ms, observed ratio **.947683**. The numerical 1.05 ratio gate passes, with identical export schema and parameter counts. **Do not claim a speedup or proven serving equivalence.** Background emulator/VM/GUI activity was observed before timing; the stipulated idle condition was not certified. No concurrent Yus model or audit work ran during timing, and unrelated user applications were not changed. [Environment disclosure](projector-v1-timing-environment.json).

![Shared-host observed serving measurements](results/projector-v1-latency.png)

Fresh-child RSS high-water spans 584,007,680–699,088,896 bytes. MPS tensor snapshots are 91,165,184 bytes and driver snapshots 1,091,272,704 bytes. These are overlapping views and must not be added; the snapshots are not peak accelerator memory. Cached startup measurements are not cold-network/reboot measurements. No smaller checkpoint is claimed.

## Verification, cost and reproducibility

All 12 exported models replay complete fit/calibration/final raw features and final logits/cosines/decisions: raw/cosine atol 1e-5, logits atol 1e-4. No mismatches. Initial fingerprints match for every run. Both fitting-only smoke gates pass. The projector receives gradients, SupCon's unused head receives none, and the direct hybrid objective matches the established implementation. 46 software tests pass.

The independent verifier checked all 12 development records/probe convergence/C rules before calibration, then all 12 cosine thresholds/source bindings before final. Afterward it independently recomputed final source-bound arrays, logits, cosines, gates, metrics, primary/factorial intervals, near-match sensitivity, calibration resampling, unknown-intent clustering and timing arithmetic/coverage. Separate direct-backbone/manual-pooling inference on 10 requests per primary seed 87 arm exactly matched saved logits. No independent retraining. Researcher interpretation was separate; both roles share this host/filesystem and are not isolated machines.

Main optimizer time totals **1,100.282783 seconds (18.338 minutes)**. This excludes loading, probes, smoke, calibration, final replay, verification, timing and full workflow overhead; it is not human effort. Projector training adds capacity and computation despite identical exports. [Training cost/gradient summaries](results/projector-v1-training-cost.json).

[Final summary](results/projector-v1-summary.json), [source-bound final records](results/projector-v1-final/), [development records](results/projector-v1-development/), [timing records](results/projector-v1-timing/), [choice seal](models/projector-v1-choice-freeze.json), [calibration seal](models/projector-v1-calibration-freeze.json), [token audit](projector-v1-token-length-audit.json), [independent reviews](projector-v1-independent-reviews.json), [plot reproducer](../scripts/plot_projector_v1.py). Model weights, auxiliary projector tensors and numeric feature/logit arrays stay local, hash-bound; they are not pushed.

A reproduction needs the pinned Bitext CSV/card and historical source caches used for exclusions. With those available and a clean local experiment output directory: `uv run python -m yus.projector_data`, then `uv run python -m yus.projector_experiment train`; seal choices, run `calibrate`, independently audit/seal thresholds, then `uv run python -m yus.projector_evaluation evaluate`, `uv run python -m yus.projector_timing`, and `uv run python -m yus.projector_evaluation analyze`. Stages refuse existing result files. The committed manifest is compared when reconstructing data; no intentional new experiment should masquerade as a replay of this freeze.

## Decision

Close the declared 12-run panel. The training attachment produces a scoped synthetic-source useful-coverage gain, accompanied by worse task-relative unknown acceptance. The full upgrade gate fails, and the default remains unchanged.

A future hypothesis is class-aware support geometry or calibration-tail stability near particular supported/unknown boundaries, with classifier held fixed and different reserved unknown intents. It requires a new protocol and independent evidence. No further score search, projector setting, objective, compression or promotion was performed here.
