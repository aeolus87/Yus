# Operation repair v1: prospective protocol

One bounded repair-feasibility experiment, authorized1November2026. No new model score or training outcome has been opened at freeze. Researcher proposal and independent verifier challenge precede execution. This repairs the **offline22,713,601parameter fold1 joint-pair teacher**, not Yus's default independently encoded classifier. The parent qualification remains failed and14prior semantic flags remain unresolved regardless of this screen.

## Question and controls

Can explicit, reviewed operation/object contrasts improve recognition of total song duration versus existing-timer remaining time versus creating a NEW timer, beyond merely continuing the original training? Compare unchanged parent, one replay-only continuation, and one targeted repair. The replay arm is an explanatory control, never a candidate selected afterward. No sweeps, rescue settings or student training.

Initialize both trained arms from exact parent weights SHA256 `4d5aeed4efbb55fbf75aa5060c72e8a8b5fae3d7328452bc3b9c4476775bbd06`. Strict load, identical tensor fingerprints, model/tokenizer revision and package hashes are checked. Six layers,384width, one retained logit head. All weights update in float32MPS/eager attention. No external machine or paid API.

## Reviewed authored data

Training:72queries,8wordingfamilies×3context/numerical variants×3classes, plus6train-only references. Evaluation:36queries,4independently authored wording families×3backgrounds×3classes, plus6new references. Split endpoints before pairs; all432training and216evaluation pairs follow same-target positive/different-target negative labels. Model scores never supply authored labels. Semantic keywords necessarily overlap; distinct values and wording introduce several generalization demands jointly. Text-only binary-character-trigram cosine and canonical overlap audit are preserved. This is not natural-user data or proof of pretraining absence.

The researcher authored training text without seeing evaluation text. The verifier authored evaluation text using abstract lexical boundaries rather than training surface forms. This is procedural separation on a shared host, not security isolation or human gold.

Before review, one train query exactly repeated an old diagnostic; its creation body was changed consistently across three contexts. The confirmed old duplicate is recorded, but a full original train draft was not saved. The revised train draft is preserved. Two fresh fork-none reviewers then saw only contract and120opaque texts, with intended labels/roles/factors/outcomes hidden. Both flagged4evaluation requests as duration of an unspecified recording. All6corresponding family/context bodies were revised consistently to specify music, before any fitting/scoring. First-round packet, data, mapping and judgments are preserved. Repeat blinded review by the same reviewers yields120/120agreement each,0unclear; some timer-display wording retains medium confidence. No cases were deleted, no intended labels or contract changed. Review protocol and all revisions are published.

## Preset continuation

Each arm200updates, batch16, seed87, AdamW LR5e-6, weight_decay.01, betas(.9,.999), eps1e-8, foreach=False,fused=False. Mean BCEWithLogitsLoss, gradient clip1, original dropout, no scheduler. Final step200only. No validation selection. Active optimization limit300seconds/arm; any exhaustion/nonfinite loss/gradient stops without replacement.

Each repair update has8old replay pairs (4positive/2random/2hard) and8authored pairs (4positive/4negative; query class uniformly sampled, then eligible pair uniformly sampled). Replay control has the identical first8old draws plus8additional old draws in4/2/2proportion. Old replay samples roots uniformly, then positive anchor and designated stratum. Pairs and directions for shared old draws match before arm-dependent shuffling. Separate RNGs87sharedpairs,88extras/shuffle,89extra-directions,90shared-directions. Same initialization/seed does not make batches, dropout trajectories or old-data exposure identical. The repair arm receives half as much old replay; this is an equal-total-budget allocation comparison, not isolation of every training-data factor.

Old replay uses only original fold1 training endpoints,1539pair rows. No old held-fold test/calibration endpoint enters replay. No new evaluation query or reference enters training. Argument values train2/7/9, evaluation4/8/11 and references differ; context/number remain coupled. Raw sentence pairs, random order during training; max128tokens, preflight blocks truncation.

## Fixed readouts and gates

Seal both final checkpoints before opening ANY new evaluation score, including unchanged baseline. Inference averages raw logits for both pair orders. Class score is the mean of its2fixed references, with fixed tie order music_duration,timer_remaining,timer_create. No reference selection. Historical36queries and6references remain a regression view, never new confirmation.

The inherited cutoff−3.635312557220459applies to individual pair means only. No new threshold, calibration fit, class-mean acceptance gate or score rescaling. Report new authored72same/144different pair acceptance separately from forced choice.

Broad preservation scores ALL471old fold1 held fitting-pool positive/random/hard pairs. These outcomes are already inspected development constraints. Also report154positive held fitting-pool calibration-pair retention as a score-scale diagnostic, without recalibration; this is not the original separate dataset calibration partition. Historical replay must agree within1e-4, preserving any nonzero difference. Arrays are saved before replay-error failure. All previous separate development/OOD and protected final partitions remain untouched.

Conjunctive engineering gates, fixed before all scores:

- Repair gets at least10/12correct in EACH new class.
- Repair gains at least6/36correct versus EACH of unchanged parent and replay control. If a baseline exceeds30, the gain can be impossible; retain the failure without changing this rule.
- Against unchanged parent, equal-root macroAUROC loss is at most.02separately for random and hard negatives.
- Equal-root macro negative acceptance increase is at most.02separately for random and hard at original cutoff.
- At most1newly rejected parent-accepted positive per old root. Gains on other positives cannot offset losses.
- Exact parameter count and serialized checkpoint byte size remain equal in all3conditions.

Report every gate, per-class/family/background results, margins, pairs, both directions and all control outcomes. These tolerances are not confidence bounds, population noninferiority or a zero-tradeoff guarantee. No bootstrap treats templated utterances as independent users.

## Resource checks and closure

All3conditions score the same216new+471broad+216historical+154old-calibration pairs:1057pairs/2114directional inputs each. Active-forward limit120seconds/batchset. No fallback device/batching change. Timing additionally uses one explicit full-set warmup and5repeats on the same432new-evaluation directional inputs/model, batch32. Report median/range; sequential same-host timing is descriptive, not a proven serving-latency bound or speedup. Loading, tokenization, I/O, auditing and reporting are excluded from active timers. Pair-reference multiplication remains; same parameters do not establish Yus single-forward latency.

Persistent start/failure/outcome guards prevent training or evaluation retry. Preserve failures. Independent verifier must check freeze/source/tokens before fitting, then independently replay all distinct evaluation outputs and audit metrics after execution. Freeze code/data/reviews/brief in git before training; seal final weight hashes in git before evaluation. No promotion, distillation or deployment.

Music duration and timer creation now receive authored adaptation despite being originally held fold1 roots. Those operations are no longer unseen during adaptation. Narrow authored labels do not relabel MTOP. Even a full screen pass leaves prior teacher qualification and semantic blockers unchanged. Stop after the fixed comparison and report the limits; future natural-data qualification and any student/compression experiment require another proposal.
