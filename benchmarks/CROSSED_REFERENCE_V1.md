# Crossed references v1: references matter, and neither bank wins universally

Keeping query text and weights fixed, changing reference examples substantially changes some answers. For the unchanged parent on old queries, the new reference bank improves music duration2/12→7/12but damages existing-timer remaining12/12→2/12. Overall26/36falls to21/36. On new queries, the same bank switch instead improves26/36→33/36. This is reference/query interaction, not a universally better bank.

Targeted repair exceeds both controls in every aggregate cell, but remains imperfect and class-dependent. Its new-query/old-bank timer creation is6/12versus parent's7/12. The prior failed teacher qualification,14semantic flags, V2gain/preservation failures and3weather-positive losses remain unchanged. No bank or checkpoint is selected, no threshold adjusted, no model promoted, and default Yus is unchanged.

![All fixed query/reference cells](results/crossed-reference-v1-results.png)

## Frozen complete comparison

Freeze commit **7c040f8** precedes every new cross-pair score. The researcher proposed the full crossing and verifier challenged pairing/source/replay limits before inference. Use both existing36-query sets and both6-reference banks, separately, for all3already-frozen checkpoints: parent, V2replay-only continuation and V2targeted repair. No new examples, targets, model fitting or reference selection.

Four216-pair cells/model produce2,592pair means and5,184directional raw logits. Both diagonals are freshly forwarded and compared with saved V2outputs, not copied and called fresh inference. The off-diagonals add1,296new pair combinations across the three models. Input is the same raw paired text and tokenizer, float32MPS/eager, batch32, no truncation; maximum52tokens. Class score is mean of2fixed references per class within each bank, fixed first-class tie rule. Banks are never pooled or chosen per query. [Brief](CROSSED_REFERENCE_V1_BRIEF.md), [freeze](models/crossed-reference-v1-freeze.json).

Every count below is authored forced-choice selection, not natural-user accuracy. Cell order is **old queries/old references; old/new; new/old; new/new**. Per-class vectors are **music duration, existing timer remaining, timer creation**, each out of12:

- Parent:26,21,26,33out of36. Class vectors(2,12,12);(7,2,12);(8,11,7);(12,9,12).
- Replay:25,21,26,33. Class vectors(2,11,12);(7,2,12);(8,11,7);(12,9,12).
- Repair:35,36,30,35. Class vectors(11,12,12);(12,12,12);(12,12,6);(12,11,12).

Repair's aggregate gains versus parent are9,15,4,2queries and versus replay10,15,4,2. These are correlated descriptive differences, not independent seed replications, significant effects or a restored qualification. In particular, do not select the36/36cell as proof of readiness or hide the creation-class regression behind the30/36aggregate.

## Paired bank changes within identical queries

Switch old→new bank with query text/target and model fixed:

- Parent on old queries:5wrong→correct,10correct→wrong,16both-correct,5both-wrong. There are17prediction changes;2are wrong→different-wrong. Total decreases5.
- Parent on new queries:9corrections,2regressions,24both-correct,1both-wrong;11prediction changes. Total increases7.
- Replay on old queries:5corrections,9regressions,16both-correct,6both-wrong;16prediction changes. Total decreases4.
- Replay on new queries:9corrections,2regressions,24both-correct,1both-wrong;11changes. Total increases7.
- Repair on old queries:1correction,0regressions,35both-correct,0both-wrong;1change. Total increases1.
- Repair on new queries:6corrections,1regression,29both-correct,0both-wrong;7changes. Total increases5.

The repair therefore makes the inspected old-query decisions relatively stable across these2banks. It does not remove bank dependence generally: on new queries, creation improves6/12→12/12with the new bank while remaining-time drops12/12→11/12. Parent's class tradeoff reverses the usefulness of the new bank between query sets.

This is a bundled intervention on reference text: wording, length, argument values and phrasing change jointly. It establishes that these bank changes affect these fixed models/queries, not which token or semantic mechanism causes the effect. Old versus new QUERYsets are not matched paraphrases; aggregate query-set differences are composition comparisons, not paired causal wording effects.

All per-query target margins, class means, predictions, factor groups and transitions are preserved. Raw margin magnitudes are not calibrated utility across models. For example, repair's old-query mean target-margin change is−3.03383under the new bank even though count improves35→36; neither count alone nor a raw margin shift proves universal robustness.

## Individual pair acceptance remains a separate problem

The original cutoff−3.635312557220459is applied only to individual pair means, never class means. Same-class acceptance out of72, followed by different-class acceptance out of144, in the same4-cell order:

- Parent:(72,144);(70,134);(71,139);(72,136).
- Replay:(72,144);(68,122);(70,130);(71,114).
- Repair:(72,44);(63,48);(61,47);(69,45).

Repair rejects far more different-class pairs, while also rejecting some intended-positive pairs. Better forced-choice selection and fewer mismatch acceptances do not establish a calibrated rejection gate or preservation. The natural weather-positive losses from V2are not re-evaluated away by this authored crossing; they remain binding, and were shared with replay-only continuation.

## Verification, cost and limits

**84software tests pass.** Preforward checks independently regenerated all4two-order token archives and verified source/weights/V2training seal/summary/arrays, unchanged contracts and diagonal plans. Persistent start/failure/outcome guards prevent retry. All models and references remain frozen.

After scoring, independent canonical raw-text tokenization and direct strict-loaded MPS inference replayed **all5,184directional logits and2,592means exactly**, without reusing the experiment's forwarding helper. Every class mean/tie/margin/factor group, paired bank-transition/class table and model contrast matches. All6diagonal control cells also reproduce BOTHhistorical directional outputs and means exactly. [Independent reviews](crossed-reference-v1-independent-reviews.json).

Recorded active forward time is3.785681seconds across all12cells, below the120-second per-model/cell ceilings. This excludes loading, tokenization, I/O, independent replay, reviews and reporting. It is not serving latency or a speedup. No training, timing-repeat benchmark, model-size change or budget/failure marker occurred.

The72queries and12references are authored, highly templated, dependent and now inspected; their earlier AI label reviews remain provisional rather than human gold. The3checkpoints are not independent seeds. Numeric/context/reference couplings prevent single-feature causal claims. No population interval or significance claim is attached. This is retrospective diagnosis, not fresh confirmation, natural-user coverage, teacher requalification or comparative competitor ranking.

Parent integrity checks reconstruct only the already permitted original fitting-pool source; separate dataset calibration/development/OOD partitions were not accessed by this experiment, and protected final remains unopened. This diagnostic scores no raw corpus requests. Model/tokenizer/source provenance remains the [teacher qualification](TEACHER_QUALIFICATION_V1.md); no weight or label changes occurred.

## Decision and next proposal

Close after publishing the complete crossing. No bank selection, additional scoring, new training or recalibration follows. The evidence strengthens narrow learnability beyond one bank while exposing important remaining reference dependence and class regressions. It does not establish that capacity or model size is the cause.

The researcher's next proposed prerequisite is a small blinded target-and-coverage audit on already permitted natural fitting-pool pairs, including the3weather losses as a declared retrospective stratum. Clarify whether an explicit operation/object contract determines same/different support, whether requested attributes are covered, and where context is missing before choosing another loss or replay ratio. AI consensus would remain provisional; no automatic relabeling, fitting or promotion follows. This proposal is **not executed here**. [Independent interpretation](../research/YUS_CROSSED_REFERENCE_V1_INTERPRETATION.md).

[Full summary](results/crossed-reference-v1-summary.json), [all scores and pair metadata](results/crossed-reference-v1-scores.json), [code](../src/yus/crossed_reference.py).
