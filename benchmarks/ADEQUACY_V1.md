# Adequacy v1: stronger controls, failed primary upgrade, promising hybrid lead

The preselected ordinary-classification (CE) challenger **fails the frozen useful-upgrade criteria**. It gives no reliable BANKING accuracy improvement and substantially worsens CLINC unsupported-request rejection. No default model is promoted. A preregistered secondary hybrid objective performs better on both tasks and rejection, but needs a new confirmation experiment and its own serving-cost test.

These are means across three separately trained seeds, not a three-model ensemble or a selected best checkpoint. The tasks have separate learned label sets; this is not a general supplied-choice decision engine.

## Primary result: CE versus contrastive training

BANKING, 1,527 procedurally held-out requests:

- Contrastive mean accuracy **91.159%**; CE **91.334%**.
- Mean CE difference **+0.175 percentage points**, below the required +0.75 points.
- Class-stratified canonical-group paired 95% bootstrap interval **[−0.677, +1.048] points**. It includes no improvement.
- Seed differences **+0.720, +0.393, −0.589 points**. One seed regresses.
- Correct-and-accepted fraction falls **88.321% → 88.103%** under the frozen familiarity gate.

CLINC150, 4,500 known-intent plus 1,000 unsupported requests:

- Contrastive known-intent accuracy **95.370%**; CE **95.852%**.
- Mean difference **+0.481 points**, paired 95% interval **[+0.118, +0.874] points**.
- Correct-and-accepted known-intent fraction improves **91.444% → 91.978%**.
- Unsupported false acceptance worsens **8.533% → 18.400%**, an increase of **9.867 points**, exceeding the allowed +2-point regression.

The bootstrap uses 2,000 class-stratified canonical-text-group resamples, retaining all three paired seeds. It describes case-sampling uncertainty conditional on those seeds, not a precise distribution over future training runs. The BANKING lockbox was newly excluded from these fits after historical task exposure; it is not certified historically untouched data. CLINC's final predictions were not used for current model selection. Public-pretraining exposure is unknown.

Five upgrade gates fail: BANKING gain size, BANKING interval, consistent BANKING seed direction, no loss of useful accepted answers, and CLINC unsupported-acceptance regression. Architecture, latency and CLINC known-intent nonregression gates pass. The [complete audited summary](results/adequacy-v1-summary.json) records every criterion, seed result and sensitivity analysis.

## Secondary hybrid result: exploratory, not a substituted winner

The fixed hybrid objective was CE + 0.1 times supervised contrastive loss. It was evaluated as a preregistered secondary arm. CE had already been selected as the primary challenger from BANKING selection data; replacing it after seeing these results would invalidate that comparison.

- BANKING hybrid mean accuracy **92.076%**, versus contrastive **91.159%**. All three seed differences are positive: **+1.310, +0.982, +0.458 points**.
- CLINC hybrid mean accuracy **96.563%**, versus **95.370%**. All seed differences are positive: **+0.800, +1.200, +1.578 points**.
- CLINC unsupported false acceptance **6.767%**, versus **8.533%**.
- Correct-and-accepted fractions also improve: BANKING **89.107%** versus **88.321%**, CLINC **92.570%** versus **91.444%**.

This is the most promising observed recipe in the panel. It has no multiplicity-adjusted confirmatory claim here and **hybrid serving latency was not measured**. Its architecture is unchanged, but unchanged parameter count is not a measured runtime guarantee. All hybrid checkpoints remain experimental, with no test-selected best-seed deployment.

A plausible hypothesis is that classification supervision helps the labels while contrastive supervision preserves geometry useful to the familiarity detector. This panel does not isolate or prove that mechanism. Confirm the frozen hybrid recipe on genuinely unused evaluation material, including rejection and randomized paired latency, before more compression or claiming an upgrade.

## What longer training established

Training longer is not a universal fix. Selection chose BANKING steps 400/1600/800 for contrastive/CE/hybrid, and CLINC steps 200/800/1600. Curves and seed spread are shown below. The chart uses only selection data, at selection-chosen learning rates; bands are seed min–max, not confidence intervals.

![Development accuracy curves](results/adequacy-v1-development-curves.svg)

Preregistered fixed 200-versus-1600 endpoint effects are exploratory. For BANKING, contrastive and CE endpoint intervals include no improvement; hybrid improves by about 0.764 points, with an exploratory interval barely above zero. For CLINC, CE and hybrid endpoint improvements are clearer in this bounded run. These multiple secondary comparisons do not replace the failed primary target. A fixed 1,600-step cap is not convergence or a capacity limit.

## Controls and resources

Every compared neural encoder starts from the original pinned six-layer MiniLM. Historical trained Yus checkpoints are ineligible because they saw rows now in the new banking lockbox. Therefore these results must not be ranked directly against the old 92.40% score on a different cohort and fitting set.

Original frozen encoder plus the selection-tuned probe scored **1,376/1,527 (90.111%)** on BANKING and **4,178/4,500 (92.844%)** on CLINC known intents. The word/character TF-IDF linear control scored **1,364/1,527 (89.325%)** and **4,170/4,500 (92.667%)**, respectively. Lexical rejection is unmeasured, not zero.

There are 18 main trajectories and 12 separate learning-rate screens: **33,600 encoder updates**, **1,075,200 sampled-message slots**, plus 160 fitting-only smoke updates. Measured optimizer time totals **39.03 minutes**; the training-artifact wall interval is **50.92 minutes**, excluding interpreter startup and later calibration/final verification. Probe fitting and preprocessing add work without encoder updates. See [cost records](results/adequacy-v1-training-cost.json). Balanced samples with replacement are not complete epochs.

All encoders have 22,713,216 parameters. A BANKING head adds 29,645; a CLINC head adds 57,750. The panel tests training, not shrinking. Classifier parameter shapes stay identical within each task.

## Local inference cost

Three randomized paired sessions across each of three seeds, 128 calibration requests per session, ten warmups, batch one, M4/MPS. Tokenization, raw pooling, classifier scoring and nearest-fit familiarity search are included. The reported values are means of session medians, not pooled request p50:

- BANKING contrastive **5.037 ms**, CE **5.155 ms**, ratio **1.0234**.
- CLINC contrastive **6.339 ms**, CE **6.313 ms**, ratio **0.9960**.

Both satisfy the predeclared 1.05 ratio bound in this local observation; this is not a statistical equivalence or deployment guarantee. No concurrent training/model inference ran during these sessions. Full per-request timings and p95 values are in [the timing record](results/adequacy-v1/timing.json).

Twelve fresh child processes measured whole-process RSS high-water of approximately **476–678 MB**, approximately **91 MB current MPS tensors** and **1.09 GB MPS driver snapshots**. These accounting views overlap and must not be added. The MPS snapshots are not peak GPU-memory measurements. Spawn, cached load and first handler took **3.79–5.11 seconds**, not a reboot/network-cold benchmark. Reference-bank component sizes are about **9.15 MB BANKING / 23.03 MB CLINC**, already part of the measured process. Neural float32 parameter-byte estimates exclude runtime, tokenizer and references.

## Independent verification and integrity

The researcher and verifier used separate contexts, read-only, on the same host/filesystem. Root implemented the study. Research recommendations and verification findings were kept separate; the verifier did not select a preferred result.

The verifier independently checked every development record, model-selection rule, source binding and checkpoint hash; recomputed all 47 calibration cosine/quantile results; audited all 47 final result artifacts; and independently reproduced the primary bootstrap effects. It also used its own tokenizer/direct-backbone/attention-mean/logit path on **40 sampled final requests across both methods and tasks**: every all-class logit matched exactly. This is independent sample inference, not an independent retraining of all models.

The runner itself reconstructed each evaluated saved model and replayed fitting/calibration raw vectors, calibration similarities, final logits and all final decisions within the declared tolerances. The archive audit checks source-bound coverage, labels/text/group hashes, score shapes, argmax, gates, timing and all reported criteria. The verifier found no material numerical mismatch. See [independent review record](adequacy-v1-independent-reviews.json).

Code and selection/calibration artifacts were committed in order: training freeze `61d126d`, choice seal `ba83fa3`, calibration seal `7244f49`, before final evaluation. The [brief](ADEQUACY_V1_BRIEF.md), [verification appendix](ADEQUACY_V1_VERIFICATION.md), [choice proof](models/adequacy-v1-choice-freeze.json) and [calibration proof](models/adequacy-v1-calibration-freeze.json) document the gates.

A pre-outcome text audit flagged one BANKING and seven CLINC lockbox requests as near fitting text. They remain in the frozen primary cohort. A separately preregistered exclusion sensitivity leaves the primary interpretation unchanged; it does not certify paraphrase independence. The lexical metadata integer-serialization failure and unchanged-method repair are preserved and disclosed in the appendix.

## Artifacts and reproduction

The selected source-bound final decisions, exported probes, lexical results and timings are in [the result directory](results/adequacy-v1/). Full all-class numerical arrays, endpoint predictions, fitting/calibration feature banks and trained safe-tensor weights remain local under `benchmarks/runs/adequacy-v1/`, with hashes in the committed records. They are not uploaded as model weights. The default CLI and prior checkpoint remain unchanged.

From a fresh checkout using the frozen protocol and without prior output directories:

```sh
uv sync --extra models
uv run pytest -q
uv run python -m yus.adequacy_data --output-dir benchmarks/runs/adequacy-v1-data
uv run python -m yus.adequacy_support --output-dir benchmarks/runs/adequacy-v1-lexical
uv run python -m yus.adequacy --device mps --output-dir benchmarks/runs/adequacy-v1
uv run python -m yus.adequacy_evaluate seal
uv run python -m yus.adequacy_evaluate calibrate
uv run python -m yus.adequacy_evaluate evaluate
uv run python -m yus.adequacy_evaluate lexical
uv run python -m yus.adequacy_timing
uv run python -m yus.adequacy_audit
```

Keep the recorded review/seal sequence when reproducing; existing outputs are refused. MPS training is seeded but not promised bitwise reproducible. Data are public under their upstream attribution licenses, and neither public-pretraining cleanliness nor real-user population accuracy is certified.
