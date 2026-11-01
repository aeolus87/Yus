# Teacher qualification v1: substantial pair gains, qualification fails

The one frozen, task-adapted joint-pair teacher has substantially better root-pair discrimination than the controls. It nevertheless **fails numeric qualification** because one held category loses too many positive matches. Separately, the locked semantic review blocks operational/distillation endorsement. No student is trained, no thresholds are changed and no model is promoted.

## Plain result

On468held-label anchors, each with one positive, one random different-root reference and one look-alike different-root reference:

- Cosine and the newly fitted affine-cosine control accept **440/468positives**, **250/468random negatives**, **460/468hard negatives**.
- The teacher accepts **447/468positives**, **123/468random negatives**, **285/468hard negatives**.

Thus127fewer random mismatches and175fewer hard mismatches get accepted, while seven more positives get accepted overall. But **GET_TRACK_INFO_MUSIC retains only11/15positive pairs**, versus15/15for controls. Its73.333%retention violates both the absolute80%floor and the control-relative90%floor. Average improvement does not erase that failure.

These are corpus-root sentence-pair outcomes, **not supported-request classification accuracy or unsupported-request false acceptance**. Root labels supply the target, not human-validated service capabilities. Yus's existing classifier/default and earlier92.366%MTOP development accuracy remain unchanged.

![Teacher qualification result](results/teacher-qualification-v1-results.png)

## Equal-root means and frozen screens

Random-negative stratum:

- AUROC **.88355→.94745**, gain **.06389**.
- Negative-pair acceptance **54.404%→27.385%**, reduction **27.019percentage points**.

Hard-negative stratum:

- AUROC **.48342→.84589**, gain **.36246**.
- Negative-pair acceptance **98.519%→62.333%**, reduction **36.186points**.

Positive retention, shared by both strata, is **94.491%→95.154%**. These are equal-root means, distinct from request-weighted counts above. AUROC is ranking quality, not accuracy.

Each stratum requires mean AUROC gain>=.05 and negative-acceptance reduction>=.05 against both controls, with both effects strictly positive in every fold. **All those mean/fold tests pass.** Every root must also retain>=80%positive pairs and fall no more than10points below the better control. **GET_TRACK_INFO_MUSIC fails**, so `numeric_qualification_pass:false`. Its one shared positive failure appears in both strata; it is not two independent failures.

The affine controls' fitted slopes are **+2.37234/+1.84004/+1.98420**, so their rankings and calibrated acceptance decisions match raw cosine exactly. They were independently trained on the new mixed pairs, not selected or reversed using outcomes. The prior negative-slope controls belonged to the old hard-only construction; they are not reused here.

## Heterogeneity remains consequential

Hard-negative teacher acceptance by fold is **91.095%/56.111%/39.792%**, versus controls100%/98.889%/96.667%. Fold0 still admits most look-alike mismatches despite improved ranking. Random-negative acceptance is **56.255%/14.293%/11.608%**. Do not present the aggregate as uniformly reliable.

The previous linear-probe alarm collapse does not recur: CREATE_ALARM AUROC is **.97222**, positive retention100%. SNOOZE_ALARM positive retention is100%, though AUROC falls from cosine.89965to.81661. This is a new initialization/adaptation/scoring recipe, not an isolated ablation of token interaction or proof of causal repair.

All eighteen roots, both strata, every protected-retention flag and all fold effects are preserved in the [summary](results/teacher-qualification-v1-summary.json). Prediction text hashes use the repository `digest(text)` convention: SHA256 of the JSON-serialized string, not raw UTF-8 text bytes. No category, threshold, pair or training setting was changed after outcomes.

## Locked semantic review: scope remains unresolved

Two fresh fork-none contexts independently reviewed the same54opaque text-only pairs: one hash-selected pair per root and positive/random/hard stratum. They were denied roots, targets, source IDs, strata, model outputs, prior reports and each other's judgments by instruction. Both completed before the parent read judgments; hashes were sealed before teacher fitting. This is separate conversational context on a shared host/filesystem, not security-enforced isolation or human validation.

Agreement counts:

- Positive18:14both same_action,2both different_action,1category disagreement,1both ambiguous.
- Random-negative18:17both different_action,1both context_missing.
- Hard-negative18:9both different_action,1both same_action,3both context_missing,5category disagreements.

There are **14unique union flags among54selected pairs**. A flag means ambiguity, context omission, reviewer disagreement or root/action discordance. It is not a population label-error estimate or established annotation corruption. Under the prospectively declared strict policy, any unresolved flag prevents operational/distillation endorsement. Numeric outcomes remain reportable under unchanged root labels; no cases are removed. Conversely, zero AI flags would not have established operational truth.

`student_experiment_endorsed:false`, independently of the numerical protection failure. [Locked categories and provisional confidences](teacher-qualification-v1-semantic-review.json), [issued rubric/provenance](teacher-qualification-v1-review-rubric.json), [review seal](models/teacher-qualification-v1-review-freeze.json).

## Model, data and execution provenance

One cached checkpoint: [cross-encoder/ms-marco-MiniLM-L6-v2, pinned revision233902d25c440f23af6f7d6e94d2946bac0bee0a](https://huggingface.co/cross-encoder/ms-marco-MiniLM-L6-v2/blob/233902d25c440f23af6f7d6e94d2946bac0bee0a/README.md). Its official card declares Apache-2.0 and MS MARCO relevance training. Original logits are not action-equivalence probabilities; this study adapts the model to corpus-root equality. The config's old name mentionsL12, but actual depth is6, width384, one scalar head. The complete adapted teacher has **22,713,601parameters**. Each saved weight artifact is **90,866,380bytes**. No weight compression was performed.

Only the original1,539MTOP fitting requests and their existing cached cosine vectors are used. Same eighteen roots, three six-label held groups and canonical endpoint splits as [pair probe v1](PAIR_PROBE_V1.md). Source row digest `7461c30b57c8fec651c629e693fa3bb324d28bbd0f5725e7b784138337a6c3f2`. No original calibration/development/OOD, official test or final-unknown requests are read/scored. No student encoder is updated. Original cache remains24NPZ files with no reserved features.

Data derives from the [official MTOP archive](https://dl.fbaipublicfiles.com/mtop/mtop.zip), CC BY-SA4.0; inherited exclusions are documented in [layer support v1](LAYER_SUPPORT_V1.md). Unknown pretraining exposure cannot be ruled out. The fitting categories and old hard pairs were already inspected, so this is exploratory development, not fresh confirmation.

Exact old positives/hard references are preserved, with one independent hash-selected other-root random reference added per anchor. Random==hard occurs in **2training anchors** and **4test anchors**; roles remain separately reported. Test arrays contain1,404stratum rows but1,400unique anchor/reference pairs. Both strata share468positive pairs and are not independent evidence.

Three task adaptations use500updates each, seed87, retained pretrained head, all weights trainable, float32MPS/eager attention, BCEWithLogitsLoss, batch16with8positive/4random/4hard roles, uniform training-root then anchor sampling. AdamW2e-5, weight_decay.01, global gradient clip1, no scheduler or validation selection. Final step500only. Controls use the same triples with equal-root, balanced-label weighting. All controls converge in4iterations; all1,500logged neural losses/gradient norms are finite. Log histories show optimization proceeded; they do not independently reproduce training trajectories or demonstrate generalization.

Teacher input is raw sentence pairs, no root names/instruction. Inference score averages both raw-logit orders; this is symmetric by definition but costs two pair forwards. Full pair lengths max49tokens; no128-token truncation. Input arrays are regenerated from the pinned tokenizer/source/plan at freeze/check, not merely self-hashed. Median absolute directional-logit gaps are **1.314/1.335/1.337**, maxima **10.295/9.198/9.181** by fold; raw order dependence remains substantial even though the defined average is symmetric. No alternative order is chosen after results.

Code/input/rubric/review seals committed **8a114f1** before fitting. All final teacher hashes/training records and scalar controls committed **839d32f** before calibration. Calibration scores/cutoffs/counts committed **40cdb2f** before the single test evaluation. Calibration uses held-root positive calibration endpoints only, lower5%quantile, accept>=; each method accepts **136/143**, **147/154**, **154/162**. No negative-based cutoff search or oracle threshold is used. [Freeze](models/teacher-qualification-v1-freeze.json), [inputs](models/teacher-qualification-v1-input-freeze.json), [training seal](models/teacher-qualification-v1-training-freeze.json), [calibration seal](models/teacher-qualification-v1-calibration-freeze.json).

## Conditional uncertainty

Two thousand paired within-root anchor-cluster resamples, fixed models, reference banks, selected pairs and cutoffs:

- Random-negative AUROC gain95%interval **[.04118,.08466]**, acceptance-reduction interval **[21.906,32.052]points**.
- Hard-negative AUROC gain95%interval **[.33060,.39367]**, acceptance-reduction interval **[32.551,39.817]points**.

Both controls have identical effects. Two thousand label-mixture sensitivity draws yield random gain **[.01905,.10695]** and reduction **[20.211,33.695]points**; hard gain **[.25691,.46324]**, reduction **[23.643,49.783]points**. These are conditional composition sensitivities, not independent training/fold confirmation or reference-bank uncertainty.

One thousand paired positive-calibration-anchor resamples alter cutoffs only. Random acceptance-reduction2.5/50/97.5percentiles **[14.346,24.873,35.838]points**; hard **[28.837,37.679,47.564]points**. Positive-retention difference percentiles **[−2.566,+.983,+3.886]points**. These do not override the fixed operating-point category failure or select new cutoffs.

## Verification, cost and closure

**65software tests pass.** The isolated verifier reconstructed every token array and review-packet membership from source before fitting. Before test access it independently refitted all three scalar controls exactly and reproduced all **918calibration directional logits** from canonical raw pairs with separate tokenizer/direct model code, exactly on the same MPS host. It checked all cutoffs/counts and strict finite weight shapes.

After evaluation, independent direct-model replay reproduced all **2,808test directional logits** exactly, maximum absolute error0. All1,404averaged/source/control scores, order gaps,36root/stratum metric records, fold/macro outcomes, protections,2,000anchor draws,2,000label draws and1,000calibration draws match (resampling within1e-15). Both54-entry review schemas/hashes and14union flags verify. No independent teacher retraining, human semantic validation or hardware-independent replication is claimed. The researcher separately recommends closing the candidate. [Reviews](teacher-qualification-v1-independent-reviews.json).

Root-stage active optimization **71.736835seconds** across all three adaptations; combined calibration/test model-forward active time **3.017275seconds** over3,726directional inputs. This excludes loading, tokenization, artifact I/O, reviews, tests, independent replay, reporting and AI/human effort. It is not full serving latency, a query-level speedup, or total workflow time. Each scored pair uses two joint forwards and references are required; the teacher is kept offline. No student performance or latency benefit was measured. No failure markers or budget overruns occurred.

Close this one teacher recipe without threshold/category exceptions, training extensions, alternative checkpoints or student distillation. It provides a stronger candidate supervisory signal on these root pairs, but fails the predeclared category protection and leaves the operational target unresolved. Preserve both the gains and failures. Any next work needs its own justified proposal and cannot treat this outcome as a passed qualification.

[Brief](TEACHER_QUALIFICATION_V1_BRIEF.md), [source-bound predictions and order logits](results/teacher-qualification-v1-predictions.json), [implementation](../src/yus/teacher_qualification.py), [plot script](../scripts/plot_teacher_qualification_v1.py).
