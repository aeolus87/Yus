# Teacher qualification v1: one local, task-adapted joint-pair recipe

Authorized prerequisite after post-pair research. Qualify one offline teacher; do not train a student, change Yus, deploy a reranker or access original calibration/development/OOD, official test or final-unknown data. Task is **corpus-root equality on reference-supported held fitting labels**, not operational equivalence or unsupported-request detection.

## Teacher and source

Use only cached `cross-encoder/ms-marco-MiniLM-L6-v2`, revision `233902d25c440f23af6f7d6e94d2946bac0bee0a`. Official pinned card declares Apache-2.0 and MS MARCO passage-ranking pretraining. Its existing logit means relevance, not same-action probability. Six layers, width384, one raw logit; retain the pretrained transformer/pooler/ranking head and adapt all parameters. This is one complete recipe, not DNNC reproduction or an isolation of cross-attention from initialization/training.

Freeze all model/tokenizer file hashes and pinned card bytes. No known task-specific MTOP pretraining is declared by the card; absence of all pretraining contamination cannot be certified. No checkpoint menu or fallback.

Use the same1,539 original MTOP fitting requests and original cached cosine vectors, eighteen root labels, three pair-probe-v1 label folds and identical canonical endpoint splits. No other request partition is opened. Six held roots per fold never train that teacher. They do supply fixed references and positive calibration examples. Fold training sets overlap and are not independent seeds. Per-fold train/evaluation candidate counts differ12versus6, and reference fractions differ. These are exploratory, already inspected development categories.

## Pairs, order and fixed adaptation

For each training/test anchor, preserve the exact old hashed same-root positive and highest-cosine other-root hard negative. Add one other-root random reference minimizing SHA256(`yus-teacher-qualification-v1|random|`+anchor ID+`|`+reference ID). Selection never uses teacher scores. Store triples in positive/random/hard order. A random reference equal to the hard reference remains in both named strata; report overlap and do not call the copies independent evidence. Calibration contains only the old positive pairs.

Input raw sentence pairs with pretrained separator/type tokens, no instruction or root-name strings. Tokenize both orders. Longest-first max128; block before training if any full tokenized pair exceeds128, no repair. Train randomly selected order per example; calibrate/test with the arithmetic mean of two raw logits. This makes the defined score symmetric at twice the pair-forward cost. Report order gaps and cost; do not use a better order after seeing outcomes.

Each fold: seed87, fixed500updates, batch16, sample8positive/4random-negative/4hard-negative pairs per update. For each role independently sample training root uniformly, then its anchor uniformly, with replacement. Randomize order and shuffle batch with the same seeded Python RNG. BCEWithLogitsLoss mean. AdamW lr2e-5, weight_decay.01, betas(.9,.999), eps1e-8, foreach=False,fused=False; global clip1, no schedule, default dropout.1, eager attention, float32MPS. Retain final step500 only. No validation selection, learning-rate/step sweep, extra teacher or MLP. Finite loss/gradient and exact architecture required; runtime/numerical failure stops without scientific-negative interpretation or substitution.

Train one affine-cosine control per fold on identical triples with C1, lbfgs,tol1e-4,maxiter5000, intercept, no feature scaling. Weight positives1/n(root anchors), each negative.5/n(root anchors), normalize weights to mean1. This gives equal-root and balanced positive/negative total weights, with half negative weight in each stratum, matching the expected teacher sampler. Convergence required. Raw cosine is the other control. Do not reopen the previous pair head.

## Blinded semantic review before fitting

Freeze a hash-selected sample of one test pair per root per positive/random/hard stratum:54pairs. Opaque shuffled IDs and texts only; hide roots, targets, strata, source IDs, model outputs, neighbors and protocol hypotheses. Two fresh fork-none review contexts, each sees only the packet and a narrow action-category rubric. They independently record same_action/different_action/ambiguous/context_missing, confidence and a short reason. Ignore differing argument values when the operation type is the same; do not invent omitted context. Same operation is not necessarily bidirectional logical entailment.

Hash/seal both judgment files before any teacher fitting/scoring. AI reviews are provisional and may share biases; they are not human validation or corpus annotation correction. Preserve all cases and labels. After locking, join the hidden roots/targets solely for a secondary discordance summary. Any ambiguous/context-dependent, reviewer-disagreement or root/action-discordant case prevents operational/distillation endorsement without further target clarification. Numeric root-pair outcomes remain reportable; the subset is not a representative label-noise estimate. Do not drop flags to rescue qualification.

## Seals, calibration and qualification

Freeze code, brief, exact plan, tokenizer cache and hashes before fits. Commit all three final teacher hashes/training records and scalar controls before calibration. Then commit teacher/control/cosine positive-calibration scores, lower5%quantile (`method=lower`) thresholds and accepted counts before held test outcomes. Higher score accepts, score>=cutoff. No teacher-score-based pair selection, negative-based threshold tuning or oracle cut selection.

Random and hard strata are **both mandatory**. On identical test anchors/pairs, calculate per-root AUROC (ties half-credit), positive retention and negative-pair acceptance. Equal-root mean per fold, then eighteen-root overall mean. For each stratum require:

- Mean AUROC gain>=.05 against both raw cosine and affine control.
- Mean negative-acceptance reduction>=.05 against both controls.
- Both gains strictly positive in every fold against both controls.
- Every held root positive retention>=.80 and at least max(raw cosine,affine control) minus.10.

These are prospectively chosen engineering feasibility tolerances, not a no-tradeoff adoption guarantee or statistical equivalence claim. Small per-root test sizes limit precision. Report every failure and all category results. Numeric qualification and semantic endorsement are separate flags. A pass permits only proposing a separately frozen student experiment. No automatic student fitting or final-set access.

## Uncertainty, budget, outputs

Two thousand paired anchor resamples within each held root/stratum (seed20261126), preserving each anchor's positive and corresponding negative pair together; fixed heads, references, mining and cutoffs. Two thousand label-mixture sensitivity draws (seed20261127), not independent-fold inference. One thousand paired positive-calibration-anchor draws per fold (seed20261128), varying cutoffs only. Shared-bank uncertainty and independent retraining variation are not covered. Random/hard overlap is reported; do not combine strata as independent cases.

Optimization active wall budget1800seconds across all1500updates. The first20updates of fold0 are a timing-only pilot continued as the same run; stop if projected1500-update optimization exceeds1800seconds. Total calibrated/test model-forward active wall budget900seconds. Loading, tokenization, artifact I/O, reviews, tests, independent audits and reporting are excluded and must not be represented as serving latency or total effort. No paid/cloud/API model inference or external machine. Report parameter/artifact bytes, active optimization/forward time and pair-order overhead. Teacher remains offline even on success.

Retain old results. Refuse refit/overwrites, checkpoint substitution, changed sampling, changed tolerances, changed labels, student training or default promotion. Runtime failure is an incomplete feasibility study, not proof of scientific failure.

Pre-fit audit hardening binds the exact issued narrow review policy and fresh-context provenance in `teacher-qualification-v1-review-rubric.json`. Regenerate every token array from pinned tokenizer and canonical planned endpoints at freeze/check, including both input orders, exact keys, shape and dtype. Reconstruct packet/mapping membership too. Before any test forward, replay calibration cosine/control scores from source vectors, teacher means from two saved order logits, and all cutoff/count values. Enforce remaining inference budget per batch and preserve calibration/evaluation failure markers as well as training failures; any marker blocks reuse.
