# Token-level similarity experiment

The [issue, implementation instruction and targets](TOKEN_MATCHING_V1_BRIEF.md) were frozen in commit `f824e66` before training. The issue is a hypothesis: a single pooled representation might lose useful evidence from individual tokens. This experiment tests whether token-level contrastive matching improves the existing small reader without increasing its deployed architecture.

## Observed outcome

The token-trained candidate fails the frozen primary target set. All six training runs completed and all saved checkpoints replayed successfully. With pooled-head deployment:

- Control mean development accuracy: **92.67%**. Token-trained mean: **91.61%**. The difference is **−1.07 percentage points**, versus a target of at least +0.50 points.
- Control mean repeated-official accuracy: **92.37%**, seed range 92.15–92.60%. Token-trained mean: **91.61%**, range 91.49–91.74%.
- Control full-handler latency summary: **5.873 ms**. Token-trained summary: **5.872 ms**. This supports essentially unchanged latency, not a meaningful speed improvement. The mean of each seed's median repeat p95 was 6.61 ms versus 6.54 ms.
- At the 1% development-quantile gate, correctly answered and accepted supported-short cases averaged **146.67/178** for control and **146.00/178** for the candidate. Unsupported accepted cases averaged **1.00/40** and **1.67/40**, respectively. These tiny authored-set differences are not statistical significance claims, but fail the predeclared no-regression gates.

Five primary checks fail: mean development gain, worst-seed development regression limit, no official regression, no useful-answer loss and no additional unsupported acceptance. Architecture/reference-size equality and the latency limit pass. Targets were not relaxed after seeing results. No token-trained checkpoint is promoted.

Actual token serving also failed to earn an upgrade. With the pooled-trained encoder, one-medoid token matching scored **85.49%** official accuracy at **6.43 ms**. With the token-trained encoder, it scored **84.36%** at **6.67 ms**. This bounded reference design performs worse than the pooled classifier. It does not isolate whether the limited reference set, training objective, normalization, or absent FastFit augmentations cause that outcome.

Some diagnostic slices move in the opposite direction: the pooled-trained encoder with token serving averages 149/178 correctly answered and accepted authored short cases, despite its lower official-cohort accuracy. This illustrates why we retain the complete evaluation rather than selecting one favorable slice. Means across seeds are not additional independent users.

The historical 92.40% single-checkpoint score is not substituted for the matched control. One new control seed scored 92.60% on the repeated official cohort; we report all three seeds rather than declaring a new best system from that test-selected maximum. The prior experimental model and normal CLI remain unchanged.

## What ran

Two training arms, three seeds each, all six original MiniLM layers, 400 fixed optimization steps per run. The fitting/development splits, query instruction, sampled messages, optimizer, learning rate, token budgets and deployment-head selection procedure match within each seed. Arm order is counterbalanced. Each trained encoder is evaluated with both a pooled-vector classifier and a token-matching classifier, for 12 trained-reader/scorer combinations.

The control uses cosine between mean-pooled content embeddings. The candidate uses a directed MaxSim score: for each contextual query token, find its strongest cosine match among reference tokens, then average those matches over valid query tokens. The contrastive objective rewards same-category messages over different categories. Padding, special tokens and the shared query instruction are excluded from matching and pooling in both arms. The encoder can read up to 256 tokens; both scoring methods use at most the first 64 content tokens. A token-budget audit is recorded separately. Long-input handling is not solved by this design.

This is not full FastFit. It uses mean instead of summed query-token scores, no class-name augmentation, no repeated dropout views, and a smaller backbone with a different training budget. At serving, token matching uses one fitting-example medoid per category, chosen using only fitting labels and pooled vectors. This limited reference set is a deliberate bounded-cost exploration, not an exhaustive retrieval search. The source idea is described in [FastFit section 3](https://arxiv.org/html/2404.12365v1).

Both training arms receive logistic-regression deployment heads with C selected by development accuracy from the same fixed grid. Those probabilities are not calibrated. The optional rejection detector is also shared: nearest-fitting-example cosine in the pooled embedding space, with the original development-only lower 1% and 5% quantiles. Thus token serving is not being presented as a new independent unknown-input detector.

## Evidence and interpretation

The [audited summary](results/token-matching-v1-summary.json) records every frozen target as pass/fail, all four training/scoring aggregate results, per-seed development differences, timing and memory definitions. Individual predictions, heads, gates and checkpoint hashes are in [the result directory](results/token-matching-v1/). No best-seed substitution or challenge-selected threshold is used.

The primary comparison is candidate versus control with the same pooled classifier at deployment. It is intended to isolate training improvements without making requests pay for token matching. The secondary comparisons expose actual token-serving cost and quality for both trained encoders. Different performance in that secondary interface cannot alone establish whether token training is beneficial.

The historical best checkpoint scored 92.40% on the inspected official cohort. Its training budget and pooling differ from the present controls: the primary comparison must use the newly trained, matched control. The official cohort is the same 2,880 requests used earlier, not untouched final data. The 227 authored challenge labels remain provisional pending independent human review. Seed variation reuses the same evaluation cases and is not a confidence interval over real users.

The targets are engineering thresholds, not statistical significance tests or release criteria. Passing them would earn more independent validation; failing them rejects this recipe as the proposed upgrade. Neither outcome establishes general arbitrary-choice reasoning capability or proves the cause of earlier errors.

## Speed, size and verification

All models have 22,713,216 encoder parameters. Pooled serving adds the same 29,645-parameter linear head. Both use a 13,816,320-byte fitting-example reference bank for the shared rejection check. Token serving also needs 77 cached 64-by-384 token arrays plus masks, **7,574,336 bytes** as padded float32 tensors and booleans. Serialized prototype file sizes are recorded separately. These are component byte counts, not process or accelerator peak-memory measurements.

Timing includes input tokenization with offsets, encoder forward pass, the selected scoring method and pooled-vector familiarity search. Each scorer has three repeats on the same 77 clean requests, batch one, M4/MPS. The summary averages per-seed median-of-repeat medians; it is not a pooled request p50. Raw repeat p95 measurements remain available. Scorers execute sequentially; the pooled scorer precedes token scoring within each checkpoint. Run order, caches and thermal state remain limitations. No startup, CPU serving or production load claim is made.

Training uses the same number of steps and sampled-message slots, not equal compute. Token matching does extra work during training and inference; unchanged neural parameter count cannot be used to hide that cost. The experiment is a fixed-budget pilot, not a convergence study.

Every saved encoder is reloaded from disk with safe weights, and cached prototypes are reloaded with NumPy pickle disabled. Both scoring methods must reproduce all 227 challenge decisions before a run is recorded. Unit tests cover negative similarities with masked padding, query averaging, finite gradients, missing content, and equivalence of pooled-score loss to the previous contrastive objective. The archive audit recomputes coverage, correctness and rejection counts and verifies model/head/prototype hashes.

A separate post-training replay also reproduces every development decision for both scorers and all six checkpoints, preserving the per-case outputs and checking their labels and text digests against the original development rows. The primary target calculation is therefore backed by saved-checkpoint development predictions as well as reported counts.

The input-budget audit found zero requests beyond 256 input tokens in fitting, development or official cohorts. Respectively, 20/8,995, 3/1,001 and 4/2,880 requests exceed the 64-content-token scoring cap. All nine long challenge probes exceed both budgets. A tokenizer warning during that audit refers to counting raw lengths without truncation; those oversized sequences are not forwarded through the model. Scored inference uses the frozen 256/64 limits.

Trained weights and prototype arrays are saved locally under `benchmarks/runs/token-matching-v1/`, which is gitignored. Head arrays in GitHub require their exact saved encoder and scoring conventions. The normal CLI and previous best checkpoint remain unchanged.

## Reproduce

Choose a new output directory:

```sh
uv sync --extra models
uv run pytest -q
uv run python -m yus.token_matching --device mps --output-dir benchmarks/runs/token-matching-repeat
```

The archiving script `scripts/summarize_token_matching_v1.py` audits the original fixed run paths and refuses to overwrite its snapshot. Seeded MPS training is not guaranteed bitwise reproducible. No paid API or external training service is used.
