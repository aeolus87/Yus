# Guarded joint-pair harness

No model or tokenizer is loaded by importing the harness, its fake tests, or the plan builder. A cached pinned candidate download is preparation only.

After source and target review, prepare `calibration.json`, `development.json` (each `{"cases": [...]}` with exactly16supported/16known-none), `target-review.json`, and `cost-pool.json` (`{"options":[...]}` exactly16distinctnative source tools; first8 exactlycompleteCALmenuunion, next8DEVSOURCE only). Run:

```
uv run --no-sync python research/joint-pair-v1/build_execution_plan.py
```

Independent tokenizer review must create `token-review.json` with status `approved_exact_joint_pair_tokenizers_only` and exact `plan_sha256`. Then run once:

```
uv run --no-sync python -m yus.joint_pair_pilot --tokens --output research/joint-pair-v1/token-audit.json
```

This loads only two pinned tokenizers and checks every complete input, without truncation or model classes. No weight loading or forwards. If overflow occurs, stop; do not change descriptions to improve scores.

Exact independent execution review must create `execution-review.json` with status `approved_exact_joint_pair_v1_execution`, exact `plan_sha256`, and exact `code_sha256` map. Review must inspect the tokenizer audit. Then run once with a new output path:

```
uv run --no-sync python -m yus.joint_pair_pilot --output benchmarks/runs/joint-pair-v1/qualification-01
```

The exclusive run folder prevents overwriting a trial. Every child validates approval, code, input, package and asset hashes before loading either model. Offline-only model loading. Twenty-eight fixed fresh workers: two calibration, two development, eighteen cold, six warm-cost. The hard parent budget is3600seconds and each child <=180seconds. Fixed cost diagnostics continue on quality failure under the prospective protocol, without retuning or training. Worker errors stop the trial and preserve logs.

Normal2/4/8menus use nativeCALdescriptions. Changed/pressure fixtures use the separately approved16native source pool; no development request/target selection. The isolated baseline uses an8-entry vector cache to make real eviction observable; this is not the old256-entry runtime. The joint model has no embedding or result cache and recomputes every pair. Whole-handler cost includes validation, tokenization, pair construction, policy and JSON serialization, with device synchronization. Launch-to-first includes the research guards and imports; model-ready first is separately recorded. NoHTTPlatency claim.

`report.json` retains raw scores, cutoffs, complete-valid-set overall/category/family counts, raw timing trials, quantiles, size/RSS and absolute/relative gates. Source unknowns cannot be silently labeled none: exactcounts fail before model loading. No protected prior held-out path is present in this harness. No runtime promotion follows from a pass.
