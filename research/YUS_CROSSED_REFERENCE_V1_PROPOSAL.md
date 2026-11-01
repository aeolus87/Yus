# Crossed references v1: separate query-set and reference-bank dependence

Prospective diagnostic proposal, 1 November 2026. User-authorized no-training follow-up to operation-repair-v2. This note edits research only; no neural forward, scoring, core-code or website change. Parent V2 remains failed, the weather preservation losses remain, original teacher qualification remains failed, and the14 provisional semantic flags remain unresolved.

## Question

The unchanged parent gets2/12 music-duration queries right on the old authored query/reference combination but12/12 on the new combination. Repair gets11/12 and12/12 respectively. Query wording and reference wording changed together, so these diagonal comparisons cannot isolate reference dependence. The question is whether changing ONLY the fixed reference bank for an identical query/model materially changes relative classification, and whether repair's narrow advantage persists across both banks.

This is a retrospective diagnostic on inspected authored texts, not new confirmation, natural-user accuracy, a new gate or reference-bank selection. No new data or target interpretation is introduced.

## Frozen complete design

Use all36 old operation-topic-v1 queries, all36 new operation-repair-v1 evaluation queries, and BOTH original six-reference banks. Preserve dataset order, class labels, first-draft/review bindings and exact text bytes. Do not include training references or training queries. Each bank has two fixed references per class. Class order stays music_duration, timer_remaining, timer_create.

Use ALL THREE already frozen V2 conditions: unchanged parent, replay-only continuation and authored repair. Bind exact checkpoint hashes from the sealed V2 summary and forbid substitute weights. Keep tokenizer, raw pair input,128-token no-truncation policy, MPS/eager/float32 and mean of both directional logits unchanged.

For every model, evaluate four cells: old queries/old references, old queries/new references, new queries/old references, new queries/new references. This is72queries×12references=864pairs/model;2,592pairs and5,184directional inputs across all three. The two original diagonal cells already have saved V2 arrays. Score the full grid once so those cells are prospective numerical replay controls, not additional evidence.

Freeze source, checkpoint, plan, array-order and tokenizer hashes before inference. Preserve a complete mapping to both saved diagonal arrays for every model. Require all diagonal pair means AND both directional logits to reproduce within1e-4 before interpreting any cross cell. Stop on unexplained mismatch, numerical failure or budget exhaustion; preserve scored evidence/failure marker without retry. Apply the frozen budget to all three conditions together (proposed120seconds active forward time, batch32); loading, preparation and reporting are separate. Model timing is diagnostic workload cost, not serving latency. An implementation brief must specify exact phase guards and the final budget before execution.

## Fixed readouts

For each bank separately, class score remains the arithmetic mean of its two reference pair scores. Argmax over the fixed class order breaks exact ties by first class. Never pool all four references/class, pick the stronger bank, choose an individual reference or alter averaging after outcomes.

Retain every pair score and directional logit. Report per model/query-set/bank:

- Complete36 query predictions, three class scores and target-minus-best-other margin;3×3 confusion and raw per-class correct counts.
- For identical queries, bank-swap transitions: correct→wrong, wrong→correct, same/wrong-class changes; paired per-query target-margin differences and raw distributions, not only net totals.
- Model contrasts on identical query/bank cells: repair versus parent AND replay, with corrected and newly broken query IDs. Report all classes, not just music.
- Same-target versus different-target individual-pair acceptances at the inherited cutoff -3.635312557220459,72same/144different pairs in each36×6cell. This cutoff is NOT applied to class means and is not recalibrated. Report counts even if saturated.
- Directional gaps and cutoff disagreements, preserving both-order means. Report existing prespecified query-family/background/form metadata without new semantic bins, relabeling or selection.

Raw logits/margins are not calibrated across model conditions; a larger margin magnitude after training is not itself greater accuracy or support probability. Within-model bank differences describe a bundled reference intervention (wording, length, argument values and phrasing), not an isolated token/semantic cause.

## Interpretation branches declared before scores

If the parent improves on the SAME old queries with new references, reference formulation contributes to the earlier failure. That is not a deployable reference fix or reason to overwrite old results. If old queries remain weak under BOTH banks while new queries remain strong, query formulation is the stronger conditional explanation. Query sets themselves are not matched utterance-level paraphrases, so this still does not isolate a particular wording property.

If repair improves the same old queries under BOTH banks versus both comparators, that strengthens the narrow learning evidence beyond a single reference bank. If its advantage occurs only with one bank, report the interaction rather than choosing that bank. If repair breaks previously correct queries, preserve those alongside gains. No branch restores the V2 gate, changes its impossible six-example gain requirement after the33/36baseline, or cancels the three old weather losses shared by replay and repair.

Do not turn these branches into new qualification thresholds. There is no model/ref selection or promotion decision. The concrete purpose is to bound what mechanism the existing results support before any further training is proposed.

## Limits and stop

The cohort remains72 authored queries with repeated templates/families and a fixed12-reference universe;2,592dependent pair scores are not2,592independent users. No population confidence interval, template bootstrap or significance claim is appropriate. Context/number/wording couplings and fold1's asymmetric task exposure persist. Both banks were authored under the narrow contract rather than representative natural reference sampling. AI label review is provisional, not operational validation.

This diagnostic does not revisit original calibration, separate development/OOD data or protected final labels/test. It does not remeasure weather with new references or change the preservation conclusions. Parameter shapes/bytes and model graph remain fixed by using the existing checkpoints; full Yus runtime and single-vector student quality remain untested.

Stop after full readout and independent arithmetic/source audit. No additional reference bank, wording edits, threshold sweep, retraining, distillation, default change or automatic next experiment follows. Preserve all prior failures and the complete crossed result regardless of outcome. No commit was made by this research task.
