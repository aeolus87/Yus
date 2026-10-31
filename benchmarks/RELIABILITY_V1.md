# Reliability challenge v1 — 31 October 2026

The saved classifier was tested without retraining or changing its parameters. The challenge and expected labels were committed as `efb87ad` before any challenge predictions. The model digest remained `38f69b9006b030efe8bd05f98ddddb50328595252ea9bda216e4f0e3982f3996`.

**Label status: AI-authored diagnostic cases, pending independent human review.** These are not independently human-validated, representative production data or a new final leaderboard. The author inspected a few upstream training examples to understand ambiguous label names before authoring the cases. No exact canonicalized matches with BANKING77 train/test text were found; paraphrase independence and pretrained exposure are not established.

## What ran

227 frozen cases: 77 clean requests, one per known category; 77 paired one-character typo variants; 24 contrastive requests in 12 pairs; 20 far-outside-category requests; 20 financial requests outside the 77-label taxonomy; and nine long-input probes with evidence at different positions. Warm timings, three fresh-process starts, memory snapshots and 72-request concurrent bursts were also measured.

## Results for the saved banking specialist

- Clean authored requests: **69/77 correct (89.61%)**.
- Typo variants: **63/77 (81.82%)**. The predicted label stayed the same as the paired clean request on 66/77; agreement can include shared mistakes.
- Contrastive requests: **18/24 (75.00%)**; only **7/12 pairs** had both answers correct.
- Unsupported requests: **40/40 received a banking label**. There is no semantic rejection path in the saved model. Five received a top-class probability of at least 0.90; three were at least 0.95.
- Supported short requests: five wrong predictions had top-class probability at least 0.90.
- Long probes: **0/9 correct**; all exceeded the 256-token reader budget. Their original lengths were 688–692 tokens. Evidence at the start was retained but still failed, so truncation alone does not explain every failure.
- There were **zero request exceptions**. Failed accuracy is not hidden as transport failure.

Illustrative failures include classifying a birthday-gift request as `age_limit` with probability 0.994, and a video-game password reset as `passcode_forgotten` with probability 0.993. A banking transfer-duration question was incorrectly classified as a missing-balance problem with probability 0.961. The exact cases and predictions are preserved in the artifacts.

## Does a confidence cutoff solve rejection?

Not established. Predeclared hypothetical thresholds were measured after prediction on the 218 short cases, including 40 unsupported cases:

- At 0.90: 114 accepted, including 10 wrong answers and five unsupported requests. Observed accepted-answer error is **8.77%** on this authored mix.
- At 0.95: 101 accepted, including six wrong answers and three unsupported requests. Observed accepted-answer error is **5.94%**.

These are diagnostic postprocessing results, not an implemented reject policy, a population risk estimate or a promised deployment error rate. No threshold was selected for release from these results. The unsupported-case prevalence and authored case selection affect these numbers. No guarantee follows from a top-class probability.

## Actual local Laya comparison

The exact same 187 supported cases were run against Laya's English checkpoint `convaiinnovations/laya`, model revision `7b928d828b7b0e022f929d9bd2e44165aa270148`, using Laya code `118d361a774c9a28cd02a78d6cf4d2af0614f422` / package 0.4.18. All 77 candidate descriptions were supplied using numeric IDs and natural-language label names. `head_max_len=1024` and `max_len=2048` were chosen to preserve options, not tuned on labels. Static preprocessing inspection confirmed 514 head tokens, 77 distinct options and no per-option token cap.

- Laya English clean: **33/77 (42.86%)**.
- Laya English typos: **28/77 (36.36%)**.
- Laya English contrastive: **13/24 (54.17%)**.
- Laya English long probes: **0/9**.
- Zero Laya request exceptions occurred.

This is a **BANKING77-trained specialist versus a general English checkpoint** on provisional banking labels. It establishes only the observed task-specific comparison. It does not rank all Laya variants, measure Laya fine-tuned on the same training data, or demonstrate broad superiority. The specialist's learned label identities and Laya's supplied candidate descriptions are different interfaces. Laya's larger input budget and architecture have different costs.

Laya warned that its shipped large-option temperature was clamped from 0.10058 to 0.5; affected confidence is uncalibrated. We do not compare calibration between the models. We excluded Laya OOD rejection: forcing only 77 banking choices would not measure its broader ability to answer a question about scope or use an explicit reject choice.

**Jev was not run.** No configured TypeSafe/Jev connection was available. No API key was requested, guessed or provisioned, no paid endpoint was called, and published vendor numbers were not substituted for measurements.

## Speed, startup and memory

Apple M4, 16 GB, MPS, float32 classifier. Over all 227 requests, warmed median was **4.16 ms**, p95 **6.92 ms**. A new process plus loading and first prediction took **3.45–5.66 seconds** across three starts. Those starts used an already cached checkpoint and OS disk caches, not a machine reboot or network download.

The classifier process had a high-water RSS of approximately **617 MB**, while MPS reported approximately **91 MB current tensor allocation** and **1.10 GB driver allocation** after the workload. These are different, potentially overlapping accounting views and must not be added together. They are not a single peak GPU-memory measurement. The earlier approximately 91 MB parameter count is not whole-application memory.

A 72-request burst with one, two and four threads produced approximately **211, 190 and 202 requests/second**, respectively. Queue-inclusive p95 latency was approximately **325, 360 and 344 ms**. No errors or changed choices occurred. This is one local shared-model burst test, not an HTTP production load test; extra threads did not demonstrate a throughput gain.

Laya's warmed median over its supported-input cohort was **186.61 ms**, p95 **235.94 ms**. That cohort excludes the 40 unsupported cases; do not directly divide it by the specialist's aggregate over 227 cases. A matched-cohort timing extract is supplied separately. Initialization included an uncached Laya download and is not comparable to the classifier's cached starts.

## Conclusions and next tests

The model is a useful narrow baseline but is not a reliable general decision engine. The largest gaps exposed here are unsupported-input rejection, typo robustness, fine-grained intent distinctions and long-input handling. No model weights, prompts or rejection thresholds were changed in response to this challenge. Treat it as inspected development evidence now; fixes need new held-out cases before a final performance claim.

Independent human review of the diagnostic labels remains outstanding. Real user requests, with permission and appropriate handling, would provide stronger evidence than more authored templates. Further comparison should include Laya fitted on the same training data and matched protocols; a Jev comparison requires actual API access.

## Reproduction and artifacts

```sh
uv sync --extra models
uv run pytest -q
uv run python -m yus.challenge --device mps --output benchmarks/results/reliability-new-run.json
uv run --with 'laya @ https://github.com/NandhaKishorM/laya/archive/118d361a774c9a28cd02a78d6cf4d2af0614f422.zip' python scripts/compare_laya_v1.py
```

The Laya script refuses to overwrite its recorded output; use another checkout/output location for a repeat. Installing the optional Laya overlay does not change the main dependency lock. Each model executes separately to avoid competing inference workloads during latency measurement.

- [Frozen cases](challenges/reliability-v1.json) and [freeze record](challenges/reliability-v1-freeze.json).
- [Full classifier outputs](results/reliability-v1.json).
- [Full Laya outputs](results/reliability-v1-laya-english.json) and [overlay environment](results/reliability-v1-laya-environment.json).
- [Challenge runner](../src/yus/challenge.py), [authoring/audit script](../scripts/make_challenge_v1.py), and [Laya adapter](../scripts/compare_laya_v1.py).
