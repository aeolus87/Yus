# Operation repair v1: incomplete because of a batch-assembly bug

The planned comparison did **not produce an accuracy result**. The replay-only control completed200updates. The targeted repair stopped while assembling its first batch, before any repair model forward, loss, backward pass or optimizer update. No new evaluation score was opened. This is an implementation failure, not evidence that explicit operation/object training helps or fails.

The original teacher, Yus default model and prior failed qualification are unchanged. No checkpoint is promoted, no student is trained, and no protected-final data is opened. The experiment's separate original calibration/development/OOD partitions were not accessed by this experiment; the permitted held fitting-pool calibration endpoints were only tokenized, not scored here.

## What was frozen and reviewed

Freeze commit **8b6e930** binds one unchanged-parent comparator, one matched replay-only continuation and one targeted repair. Each trained arm was to use200steps, batch16, LR5e-6 and the same original fold1 initialization. The control and repair share8old replay pair/direction draws per update; the repair replaces the other8old draws with reviewed authored contrasts. No tuning, rescue arm or evaluation preview was authorized within this frozen run. [Brief](OPERATION_REPAIR_V1_BRIEF.md), [freeze](models/operation-repair-v1-freeze.json).

The researcher authored72training queries and6references; a separate verifier authored36evaluation queries and6references using distinct wording families. A prescore exact-overlap check caught1training query repeated from the old diagnostic; its family was revised consistently. The full first training draft was not saved, but the confirmed duplicate and later draft are recorded.

Two fresh blind AI reviewers then independently flagged4evaluation requests as duration of an unspecified recording. Six family/context variants were made explicitly musical before any fitting or scoring. Both repeated blinded reviews agree with all120intended labels,0unclear. Some indirect timer-display queries retain medium confidence. Original ambiguous packet, data and judgments remain preserved. This is provisional contract-aware AI review, not human gold. [All review materials](operation-repair-v1-review-protocol.json).

Text-only character-trigram train/evaluation nearest similarity peaks at.469486, with0at or above.95and no canonical exact overlap. This supports absence of these particular duplicate patterns, not natural-user independence, causal isolation or pretraining absence. [Overlap audit](operation-repair-v1-overlap-audit.json).

The prefit verifier independently checked every source/token partition, review seal and200matched schedules. Maximum pair length52tokens, no truncation. **75software tests passed before fitting.** These checks missed the mixed-source array assembly path: reconstructing each token archive and validating sampler schedules separately did not exercise collating their rows together.

## Exact failure and preserved evidence

The old replay archive is globally padded to44positions, while the authored training archive is padded to49. The first mixed batch needs45positions. Original code slices every selected row to45then uses `np.stack`; an old row remains44positions while an authored row becomes45. NumPy therefore raises `ValueError: all input arrays must have the same shape` before the model is called.

The independently verified replay control has200ordered finite updates,22,713,601parameters and90,866,380serialized bytes. Its weight SHA256 is `8e5625a130487544baba65fb666fb0f2334b11ab015c74b734b99fdab27e65b3`. Its9.448288seconds is active optimization only, not experiment effort or serving latency. The original checkpoint, training history, start marker and failure marker remain local; the public [execution record](results/operation-repair-v1-execution.json) preserves hashes/history/failure without publishing raw MTOP text.

There is no completed repair checkpoint, training-completion seal, evaluation-start marker, score archive or efficacy summary. The frozen accuracy, preservation and resource gates were **not evaluated**, rather than numerically failed. A completed control alone cannot answer the repair question.

## Prospective correction, without restarting this run

The new [batch helper](../src/yus/pair_batch.py) allocates a common selected-batch width, fills input IDs with the explicit tokenizer padding ID and fills masks/type IDs with zero. It copies only each selected orientation's valid prefix. The helper validates nonempty binary right-padded masks and pair indices and does not mutate source archives or consume sampling RNG.

The helper is deliberately **not wired into the frozen experiment**. Its source, freeze and no-retry guards remain unchanged. No repair update or evaluation was restarted.

Root and independent verifier separately exercised all400frozen schedules/6,400selected rows using CPU array assembly only. Active token IDs, attention masks, segment IDs and directions match exactly; padding is correct. Batch widths are20–44for replay and36–49for repair, and the actual45-position first failing batch now assembles correctly. Portable tests also cover the exact44/49→45case, nonzero padding ID, both orientations, source immutability, trimming and invalid masks/indices. **79software tests pass after preparing the helper.** [CPU dry run](operation-repair-v1-padding-dry-run.json), [independent reviews](operation-repair-v1-independent-reviews.json).

This establishes array-assembly correctness on the tested cases, not successful optimization, numerical equivalence, faster inference or improved accuracy. No model forward was used to test the fix.

## Decision and next experiment

Close this run as incomplete under its frozen stop rule. Preserve the failure instead of quietly retrying it. The independent researcher and verifier agree that no scientific efficacy conclusion follows. [Research interpretation](../research/YUS_OPERATION_REPAIR_FAILURE.md).

A separately authorized fresh version can keep the exact scientific recipe, data, labels, controls, initialization, thresholds and gates, with only the mechanical padding correction. Prefer restarting both prescribed arms from the original teacher under a new freeze; do not select settings from the completed control's training loss or preview evaluation. Wire and exercise the actual future training path before that freeze. A full successful comparison would still leave authored-data limits, changed exposure of previously held operations and the prior semantic qualification blocker intact.
