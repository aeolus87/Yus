# One bounded operation-target repair experiment

Research proposal, 1 November 2026. This repairs the offline fold1 joint-pair teacher recipe, not Yus's independently encoded serving model. No student training, distillation, original development/OOD or protected-final access is proposed. Prior qualification remains failed and prior semantic flags remain unresolved. Researcher and verifier coordinated design without sharing the new evaluation wording with the training-data author.

## Why this experiment

The fixed teacher recognizes existing-timer state and timer creation on all twelve authored examples of each, but recognizes music duration on only two of twelve. The complete reference grid also distinguishes three reference-sensitive failures from a duration request broadly confused with timer creation. These observations justify testing explicit operation/object supervision. They do not establish a general querying-versus-command deficit or prove a causal shortcut. All old diagnostic outcomes are inspected and cannot be fresh evaluation.

The training target is narrow and explicit: retrieve total song/track duration; retrieve time remaining on an existing timer; create a NEW timer. This is an authored contract, not a relabeling of broad MTOP roots. Same target defines positive pairs; different targets define negatives. No current teacher score, pseudo-label or generated teacher rationale supplies truth.

## Data and independent wording

`benchmarks/challenges/operation-repair-v1-train.json` contains72 unique utterances: eight wording families by three shared context/numerical variants by three classes, plus six training-only references (two/class). Schema is `contract`, `class_order`, `queries[{id,family,context,duration_word,target,text}]`, `references[{id,target,text}]`. Training values are two/seven/nine; creation reference values are five/three. Context and number are coupled and are not independent causal factors.

A separate author prepares36 evaluation queries, twelve/class, and six evaluation-only references before any scores. The author was told training lexicon/family constraints but did not supply evaluation text to the training author. Reserve substantially different sentence structures and wordings, not edits of the same templates. Exact canonical/near-duplicate and phrase-overlap audits must be reported before freezing; semantic keywords necessarily recur. New wording means held from this adaptation, not certified absent from pretraining. Evaluation values four/eight/eleven differ from training, adding an explicit argument-invariance demand.

Prescore draft1→draft2 correction: validation found one canonical TRAIN overlap with the historical36-query audit (`train-total_extent-neutral-timer_create`). Before blinded review, freeze or scoring, the timer-creation wording in that family was changed consistently across all three context variants. The semantic target and numerical values are unchanged. This is a source-overlap correction, not a response to model outcomes; preserve the draft1 record in the preparation history.

Fresh blinded review must classify all training and evaluation utterances/references against the contract with intended labels hidden, flagging ambiguity. Seal judgments before model fitting/scoring. Any prescore disagreement requires explicit resolution and preserved version history before freeze, never post-score deletion. AI agreement remains provisional, not human validation. No old36 query or old six diagnostic references enter the new evaluation.

## Exactly two preset continuations

Start both arms from the identical sealed fold1 adapted teacher, preserving a separate unchanged-parent comparator. Keep model/tokenizer/raw pair format, float32MPS/eager attention, max128 with zero truncation, random training input order and mean-of-both-orders evaluation. Retain its existing one-logit head and adapt all parameters.

Each arm receives200 updates, batch16, seed87, LR5e-6, otherwise parent AdamW settings and clipping. No schedule, validation selection, early accuracy stopping, retry, checkpoint choice or extra arm. Retain final step200. Use separate RNG streams so the first eight old replay draws per update are identical between arms.

- Repair: eight old replay pairs (four positive, two random negative, two hard negative) plus eight authored pairs (four same target, four different target). Balance authored anchor classes; choose anchors/references without model scores. Use all six training references as a fixed eligible bank; same-class versus different-class labels follow the authored contract. Freeze pair list/sampler before fitting.
- Matched replay control: the same first eight old replay pairs plus eight additional old pairs in the same4/2/2 proportions from an independent fixed stream. Same total steps, batch size, initialization and optimization settings.

This control tests semantic-target allocation against continued replay under an equal total budget. Repair necessarily uses fewer old replay draws; equal total budget does not isolate every data-exposure effect. The unchanged parent distinguishes continuation from no continuation. Three conditions are not three independent seeds.

## Frozen evaluation and decision

Seal both final weight hashes before opening new evaluation scores, including unchanged-parent scores. Use all36 by six new references and both input orders. Class score is mean of two reference scores; argmax with fixed class order. Do not apply the inherited cutoff to class means. Report raw pair scores and original-cutoff pair acceptances separately. Replay immutable old control cells within1e-4 before interpretation.

Preservation uses all old fold1 held fitting-pool test pairs (positive/random/hard), with the original cutoff unchanged and no recalibration. These categories/outcomes are inspected: preservation is a development constraint, not fresh confirmation. Music and timer creation now receive authored adaptation, so old label withholding no longer applies to those operations.

Root's concrete feasibility gate, to be frozen before any baseline/evaluation scores:

- Repair gets at least10/12 correct in every new class and at least six more correct of36 than BOTH unchanged parent and replay continuation.
- Against unchanged parent, old equal-root macroAUROC drops no more than.02 in EACH negative stratum; macro negative acceptance increases no more than.02 in EACH stratum; each old root loses at most one accepted positive.
- Parameter count and serialized parameter-byte size remain invariant; no extra inference module/reference-policy change is introduced. Report any numerical/runtime failure separately and stop without substitution.

These are engineering tolerances, not significance tests or no-regression guarantees. A six-example gain can be ceiling-limited if a comparator already scores above30/36; disclose that outcome without weakening the sealed criterion. Do not bootstrap36 authored texts as independent users. Report every class, wording family, context and pair error, including failures of the matched control. Numeric success does not clear the prior operational semantic blocker or automatically endorse distillation.

## Cost, size and stopping

Two200-step continuations total400updates, one final checkpoint each. Freeze a conservative local active-optimization budget before execution (proposed600seconds total) and stop on exhaustion/nonfinite loss or gradient; no paid service/external machine. Use the first fixed updates only for timing, continuing the same run, with no data-dependent hyperparameter change.

Both trained arms retain the exact teacher architecture and parameter shapes. Paired timing uses the same frozen216 new pairs, both orders, batch32, identical warmup and five repeats/model; report median and range, not a speedup claim. Host variation limits a small timing comparison. This remains a joint-pair offline teacher, not a one-forward independently encoded student or evidence of unchanged full Yus latency.

Stop after the sealed comparison. A pass supports only narrow learned operation distinctions under authored held wording plus measured preservation. Failure constrains this fixed data/loss/budget. Neither outcome authorizes threshold tuning, more authored variants, new references, student training, deployment or protected-final access. A future natural-data confirmation and explicit production target contract would still be necessary.

No model fitting, scoring, core-code editing or commit occurred during this research. Only this proposal and the authorized TRAIN dataset were written.
