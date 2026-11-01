# Experiment pipeline verification

1 November 2026. The reusable runner and isolated model worker are implemented. This milestone verifies experiment engineering, not a new Yus model's quality.

## Verified behavior

- **109 tests pass**, including source qualification suppression, full valid-action sets, split/request/API lineage overlap, protected-input rejection before open, independent calibration thresholds, immutable run directories/results, candidate weights+manifest tampering, first-pass/changed-option resource gates, heldout regression and post-evaluation failure accounting. Fake workers exercise the complete stage flow without requiring a qualified real corpus.
- The actual M4/MPS artificial mixed-batch smoke passed in `engineering-smoke-04`: 2/8/3-option cases include positive, NONE and multiple-valid labels. One real AdamW step changed word embeddings and the first transformer attention block. Gradients were finite; the only missing gradients were the known unused pooler tensors. Checkpoint reload score difference was **0.0**.
- Original-baseline and saved-artificial-checkpoint scoring both passed in separate fresh processes. Live parameters were 90,852,864 /90,852,872 bytes; serialized weights 90,868,376 /90,865,944 bytes; process peak RSS 469,483,520 /530,481,152 bytes respectively. These three artificial cases are not a latency benchmark, accuracy test or inference eligibility result.
- The final real-data invocation, `source-gate-final`, stopped in data validation in about 0.004 seconds. No model worker, actual corpus training, calibration or evaluation ran. It reports the failed qualification, missing exact dataset qualification binding, corpus declarations and explicit split prerequisites. Adding metadata alone cannot repair the failed label qualification.
- Independent design review found and resolved a worker resource-field mismatch, missing heldout baseline comparison, checkpoint mutation window and cached-only latency eligibility. Subsequent saved-record/hash review confirmed all seven actual smoke checks, checkpoint integrity, artificial-only scoring and real-data early stop.

## Defects caught during integration

`engineering-smoke-01` stopped before a forward/optimizer step because the installed SentenceTransformer names its registered child `model`, not `auto_model`. Tensor identity now binds the exact BERT weights instead of assuming wrapper-name strings. `engineering-smoke-02` stopped before a forward/optimizer step because tokenization also returns string modality metadata. Device transfer now applies only to tensors and preserves metadata. Both defects have regression tests and explicit amendment records; original failed runs remain preserved.

`engineering-smoke-03` passed the optimizer/save/reload mechanism. Version 04 additionally exercises baseline/candidate fresh score workers. These were disclosed engineering corrections and expanded integration checks; no model/template/data selection or real benchmark retuning occurred. Two successful smoke runs each performed one artificial step from the original encoder; neither is a trained research challenger.

## Evidence and use

[Usage and corpus contract](../docs/experiment-pipeline.md), [checked-in recipe](experiments/applicability-bce-v1.json), [independent execution verification](../research/pipeline-v1/execution-verification.json).

Machine artifacts are under `benchmarks/runs/pipeline-v1/`: frozen code/assets/package manifests, job inputs, stage results/errors, worker logs, raw timings, checkpoint fingerprints and final reports. Smoke weights remain locally cached and git-ignored; they are artificial test artifacts, not a model release.

The protected 300-case confirmation was never opened. Existing runtime/profile and measured model quality remain unchanged. Automatic promotion remains disabled. Next prerequisite: a larger qualified complete-valid-set corpus with family-separated training, development, calibration and evaluation groups; the existing provisional 33-unit seed does not meet that contract.
