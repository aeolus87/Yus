# Operation repair v2: narrow improvement with a failed preservation screen

The completed targeted repair selects **35/36new authored requests**, versus **33/36for both unchanged parent and matched replay-only continuation**. On the already inspected historical diagnostic it selects35/36versus26/36parent and25/36replay. This supports learning some narrow distinctions under these fixed references, not a general Yus accuracy gain.

**The frozen joint screen fails.** The gain is2rather than the required6against each control, and the repair newly rejects3previously accepted weather-positive pairs, exceeding the allowed1per root. Parameter count and serialized bytes remain unchanged. No model is promoted; prior teacher qualification and14semantic flags remain unresolved. The default Yus student/classifier is untouched.

![Authored gains and preservation losses](results/operation-repair-v2-results.png)

## Execution, correction and prescore seals

The first run stopped before its first repair update because independently tokenized replay/authored arrays had different padded widths. That [incomplete v1](OPERATION_REPAIR_V1.md), its original code, failure markers and completed control remain preserved. No evaluation was opened in v1. V2 is a transparently recorded mechanical successor under the user's existing completion authorization, not a silent retry or selected scientific setting.

V2 keeps every scientific setting, data item, target, reference, threshold, gate, seed and schedule unchanged. Its only model-path correction assembles mixed token rows at a common selected-batch width, preserving active IDs/masks/segment IDs/orientations and labels. The actual corrected training path was independently exercised for400batches/6,400rows without neural inference. Both arms then restarted from the original fold1 teacher; neither reused v1 control weights.

Freeze commit **c047496** precedes fitting. Both final200-step checkpoint hashes were sealed in **7036ece** before any evaluation, including parent baseline. Same original initialization tensor fingerprint, fixed LR5e-6, batch16, all weights, mean BCE and original AdamW/clipping. No checkpoint selection, new setting, label adjustment, reference selection, threshold search or rescue tuning followed outcomes. [Amendment](OPERATION_REPAIR_V2_BRIEF.md), [freeze](models/operation-repair-v2-freeze.json), [training seal](models/operation-repair-v2-training-seal.json).

The repaired teacher has **22,713,601parameters**,90,866,380serialized bytes, exactly the same as both controls. This is a joint-pair offline teacher experiment, not a smaller model, a student improvement or a one-forward serving engine.

## New authored wording and historical regression

New36-query forced-choice counts, each class has12queries:

- Parent:12music duration,9existing timer remaining,12timer creation;33total.
- Replay control:12music,9timer remaining,12creation;33total.
- Targeted repair:12music,11timer remaining,12creation;35total.

The2new correct selections are both existing-timer requests from the same wording family under different backgrounds. These are not two independent user discoveries. The repaired model still misses one new existing-timer request. Full margins, groups, class scores and pair outcomes are preserved.

Historical36-query counts:

- Parent:2music duration,12timer remaining,12creation;26total.
- Replay:2music,11timer remaining,12creation;25total.
- Repair:11music,12timer remaining,12creation;35total.

The historical music gain is large and differs from extra replay alone, but these are known inspected stress cases, not fresh confirmation. New queries AND new reference texts changed together. Parent music goes2/12on old conditions to12/12on new conditions without any training; this demonstrates that weakness is conditional on the authored query/reference setup, not that all song-duration requests fail. It does not yet separate query wording from reference-bank effects.

The6-query gain rule was frozen before the33/36baseline was opened. A baseline above30makes it mathematically impossible. This design ceiling is disclosed without weakening the rule; failure of that gate alone is not evidence that repair cannot help. The independent preservation failure still blocks promotion.

## Broader preservation and shared continuation drift

All471old fold1 held fitting-pool positive/random/hard pairs are scored with the original cutoff−3.635312557220459, without recalibration. These are inspected development constraints, not natural-user or protected-test confirmation.

Against unchanged parent, repair's equal-root macroAUROC increases from.977222to.981852for random negatives and.854734to.857749for hard negatives. Macro wrong-root acceptance decreases14.2929%→5.5556%random and56.1111%→48.0808%hard. These satisfy the frozen ranking/negative-preservation tolerances.

However, macro positive acceptance decreases93.3333%→91.6667%. Weather positives accepted go26/30→23/30. The3new losses breach the1per-root protection; gains elsewhere cannot hide them. Broad music acceptance remains11/15, unchanged from the failed parent qualification despite the narrow historical authored improvement.

Importantly, **replay-only continuation loses the exact same3weather positives**, not merely the same count. Replay additionally loses2timer-creation positives; repair loses0there. Thus weather drift is not uniquely attributable to the new authored examples. This does not isolate its cause: continued optimization, replay allocation, score changes and other factors remain coupled. Both directions of each repaired weather pair fall below cutoff, so changing only directional averaging would not repair those losses.

The154old positive held fitting-pool calibration pairs retain147parent,145replay and146repair acceptances. No new threshold is fitted. This is a scale/operating-point diagnostic; the original separate dataset calibration partition is not used.

The gate vector passes per-class minimum, parameter/byte invariance, both macroAUROC and both negative-acceptance constraints. It fails gain versus parent, gain versus replay and per-root positive preservation. Random/hard positive-protection entries refer to the same positive endpoints, not two independent weather failures.

## Ranking is separate from pair acceptance

Class choices average each class's two fixed reference pair scores. The inherited cutoff applies only to individual pairs, never class means. On new authored pairs, parent accepts72/72same-class and136/144different-class; replay71/72and114/144; repair69/72and45/144. On historical pairs, repair accepts72/72same-class and44/144different-class, versus parent72/72and144/144.

These changes are useful diagnostics, not a validated request rejection gate. Improved forced-choice ranking can coexist with rejected same-class pairs and accepted different-class pairs. The prior teacher is not qualified by this narrow audit.

## Independent verification, resources and limits

**81software tests pass.** Separate canonical raw-text tokenization and direct strict-loaded MPS model inference independently reproduce all **6,342directional logits and3,171pair means exactly**, across3models×1,057pairs/model. No experiment forwarding helper was reused in that replay. Class means/ties/margins/groups, every broad per-root/stratum metric, calibration retention, all gates, histories, weights and initial fingerprints match. This verifies the recorded fixed models, not an independent training trajectory or hardware replication. Original parent broad replay also matches exactly.

Both V2trained arms have200ordered finite updates. Active optimization is9.960426seconds replay and10.990765seconds repair,20.951191combined. The failed v1 control separately consumed9.448288active seconds. These exclude token assembly/loading, I/O, reviews, verification, reporting and full effort.

Five repeated432-directional-input bulk forwards give median303.380msparent,306.934msreplay and306.380msrepair, after an explicit warmup. Observed ranges overlap. This sequential same-host comparison supports no speedup or serving-latency guarantee. It excludes model loading and most workflow work, and each set contains216reference pairs. Same model size is established; faster or smaller Yus is not.

The72training queries and36evaluation queries are authored, highly templated and dependent, with context/numerical couplings, only2references/class and provisional AI-reviewed targets. New wording was authored separately before scores, not sampled from users. Argument values also differ. Music and timer creation now receive authored training despite original fold1 withholding, so these operations are not unseen during adaptation. No separate dataset calibration/development/OOD partition was accessed by this experiment; protected final remains unopened. MTOP replay derives from the permitted original fitting pool, with source/provenance and CC BY-SA4.0 attribution in the [parent qualification](TEACHER_QUALIFICATION_V1.md). Public exports omit raw MTOP text.

## Decision and next move

Close V2 with a failed screen and preserve every outcome. No more fitting, recalibration, new examples or promotion in this experiment. The evidence supports narrow learnability without extra parameters, alongside an unresolved preservation tradeoff and strong query/reference dependence.

Before another training method, the researcher's concrete next proposal is a fixed crossed-reference diagnostic: old/new queries against BOTH old/new reference banks, for all3already-frozen models. That would separate currently coupled query and reference changes without changing weights or choosing a winning bank. Treat it as retrospective diagnosis, not fresh confirmation. Separately examine the shared post-continuation cutoff losses; do not retune the threshold using these test losses. No such new diagnostic or training has been executed here. [Independent interpretation](../research/YUS_OPERATION_REPAIR_V2_INTERPRETATION.md).

[Summary](results/operation-repair-v2-summary.json), [all scores and pair metadata](results/operation-repair-v2-scores.json), [independent reviews](operation-repair-v2-independent-reviews.json), [code](../src/yus/operation_repair_v2.py).
