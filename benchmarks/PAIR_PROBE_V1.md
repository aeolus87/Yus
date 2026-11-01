# Pair probe v1: ranking improves, advancement fails

The frozen linear checker fails the prespecified advance screen. It extracts some information beyond an affine transform of cosine, but its reduction in different-root pair acceptance is too small. Close this precise recipe without tuning, extra heads or model replacement.

## Plain result

Tested 936 sentence pairs from 468 anchors across eighteen root labels. Each anchor has one same-root reference and one nearest different-root reference. Each label's predictions come from a head trained on twelve other labels. Held labels supply their own references and positive calibration examples: this is **reference-supported label transfer**, not zero-shot unknown detection.

On this deliberately difficult pair task, equal-label means are:

- Raw cosine: AUROC **0.48342**, different-root acceptance **98.519%**, same-root acceptance **94.491%**.
- Learned affine-cosine control: AUROC **0.51658**, different-root acceptance **97.582%**, same-root acceptance **95.305%**.
- Linear pair checker: AUROC **0.57981**, different-root acceptance **94.521%**, same-root acceptance **94.510%**.

AUROC measures ranking, not classification accuracy. Different-root pair acceptance is not unsupported-request false acceptance. The existing Yus classifier and its 92.366% supported-request accuracy on the earlier MTOP development task are unchanged.

Request-weighted pair counts provide a separate view: cosine accepts 440/468 positives and 460/468 negatives; the affine control 448/468 and 458/468; the checker 446/468 and 443/468. Against the affine control, fifteen fewer negative pairs get accepted, but two fewer positive pairs also get accepted. These counts must not be confused with the equal-label percentages.

![Closed pair-probe results](results/pair-probe-v1-results.png)

## Frozen targets and outcome

Require mean AUROC gain>=.05 and mean negative-acceptance reduction>=.05 against **both** comparators, with strictly favorable direction for both metrics in every fold.

- Mean AUROC gain versus cosine **+.09639**: passes.
- Mean AUROC gain versus affine control **+.06323**: passes.
- Mean negative-acceptance reduction versus cosine **3.998percentage points**: fails5points.
- Mean negative-acceptance reduction versus affine control **3.061points**: fails5points.
- Every fold favorable against both comparators: passes.

`advance_screen_pass:false`. No post-result settings or extra candidates were tried. An exploratory advance screen was never a no-tradeoff adoption test; the failed screen does not establish a deployable improvement.

## Consistent fold direction hides category failures

Fold0/1/2 AUROC gains versus affine control are **.03601/.06248/.09121**. Their negative-acceptance reductions are **2.778/2.778/3.627points**. All are positive, but absolute checker AUROC is only **.57630/.60897/.55416**, with different-root acceptance **92.190/95.000/96.373%**.

The label-level behavior is uneven. CREATE_ALARM AUROC falls from cosine's **.90667** to checker's **.09000**; SNOOZE_ALARM from **.89965** to **.13149**. The affine control also fails those categories, so these examples are not proof that the larger head alone causes the reversal. SNOOZE_ALARM positive acceptance falls **100%→58.824%**, and CREATE_TIMER **100%→86.667%**, versus raw cosine. Other categories improve enough to offset these losses in fold averages. All eighteen label results remain in the [summary](results/pair-probe-v1-summary.json).

## Why the extra control mattered

Before fitting, the independent researcher noted that randomly selected positives versus maximum-cosine negatives condition pair construction on the baseline score. Simply learning to reverse cosine could then look like an action-understanding gain. We added one two-parameter affine-cosine logistic control per fold, trained/calibrated on identical pairs with identical optimizer settings. Its slopes are **−3.36112/−3.80807/−3.46559**. This confirms the control was necessary for interpreting this construction; reversing similarity is not a general routing recommendation.

The checker outperforms that control on mean ranking, so its gains are not explained solely by a single affine cosine reversal. That does not demonstrate semantic action understanding or resistance to other sampling artifacts. Same-root annotations are provisional supervision for this adapted task, not human-validated operational equivalence.

## Source, freeze and execution

Only original MiniLM block-6 cached fitting vectors and their existing root labels were used: **1,539requests**, eighteen labels, source-row digest `7461c30b57c8fec651c629e693fa3bb324d28bbd0f5725e7b784138337a6c3f2`, feature-file SHA256 `bf319241172b8b474d3003a38f12c3039ab54a738e54cd9f947c0a464a285a7b`. No encoder forward/update, new raw-source review, original calibration/development/OOD scoring, generated examples or protected-final access occurred. Existing semantic/context uncertainty remains documented. Data derives from the [official MTOP archive](https://dl.fbaipublicfiles.com/mtop/mtop.zip), CC BY-SA4.0; inherited exclusions and cache provenance are documented in [layer support v1](LAYER_SUPPORT_V1.md). The old layer-support cache still contains exactly24NPZ files, with no new reserved features.

The prepare-only pre-review seal and exact local code/brief/plan were preserved before adding the confound control. No heads or outcomes existed then. The definitive freeze requires the amended endpoint/pair plan to match the original exactly. [Prior seal](models/pair-probe-v1-pre-review-freeze.json), [definitive freeze](models/pair-probe-v1-freeze.json).

Code, brief and definitive freeze committed **7a7ed3a** before all fits. Exported heads and positive calibration seal committed **1c6f570** before any held-out test scoring. Independent pretest replay occurred before the one evaluation.

Three SHA-defined held-label groups of six, with twelve other labels training each head. Fold training pair counts **1064/1026/998**. Held reference counts **190/205/217**, positive calibration anchors **143/154/162**, test anchors **146/157/165**. Canonical endpoints split before pairs; no endpoint role overlap within a fold. Calibration/test share fixed references. Across folds training labels overlap, so these are not three independent seeds. Training/evaluation have different competing-label counts and reference fractions, limiting causal interpretations of transfer.

Float64 unit-normalized features `[abs(u-v),u*v]`, C1 logistic regression, lbfgs, tol1e-4, max_iter5000, intercept, no feature scaling or model search. All six candidate/control fits converge in4–10iterations; no fallback. A failure of this regularized linear recipe does not rule out information accessible to other features, optimization or nonlinear/token-level methods.

For every method/fold, calibrate on positive held-label calibration pairs only, lower5%quantile, accept>=cutoff. Accepted calibration counts **136/143**, **147/154**, **154/162** for each method. The original Yus calibration requests are never used. No threshold search, oracle frontier or candidate rescue was performed.

## Conditional uncertainty

Two thousand paired anchor-cluster resamples, retaining each anchor's positive/negative pair together within label, fixed heads, reference banks, pair construction and cutoffs:

- AUROC gain versus control **.06323**,95%interval **[.04013,.08939]**.
- Negative-acceptance reduction versus control **3.061points**,95%interval **[1.580,4.641]points**.
- Versus cosine: AUROC gain interval **[.04169,.15144]**, acceptance-reduction interval **[1.906,6.187]points**.

These are conditional on the selected banks and three overlapping fitted models; reference-bank uncertainty, encoder training variation and fresh-intent confirmation are not covered. Two thousand label-mixture sensitivity draws give control-relative AUROC range **[.03087,.09677]** and reduction **[.926,5.654]points**; cosine-relative AUROC range includes zero. They describe changing label composition, not independent-run confidence.

One thousand paired positive-calibration-anchor resamples change cutoffs only. Control-relative acceptance-reduction2.5/50/97.5percentiles **[−.655,2.135,4.000]points**; positive-retention difference **[−2.233,−.098,1.896]points**. This sensitivity is not a new confidence interval or evidence that calibration fixes the recipe.

## Verification, cost and decision

**61software tests pass**. Before evaluation, the isolated verifier independently refitted only the declared training pairs and reproduced all six exported parameter sets exactly. It checked source and endpoint isolation, hashes, convergence, positive-only calibration cutoffs and counts. After evaluation it independently verified all936pair scores/decisions, eighteen per-label and three fold outcomes, every screen, anchor/label resampling and calibration sensitivity. No mismatch found. The isolated researcher separately rejects advancement. These are separate review contexts on the same host, not independent laboratories or human semantic validation.

Root prepare/train/calibrate/evaluate CPU totals **2.709420seconds**, plus **.272938seconds** for the preserved initial prepare-only draft. This excludes interpreter startup/imports, tests, independent refitting/audits, reporting and AI/human effort. It is not serving latency. Each candidate head has **769parameters**, **6,152numeric bytes in float64**; each control two parameters. The three-head JSON artifact is68,901bytes including controls/metadata. No float32 serving export, compression, full-handler timing or model-size benefit was tested. Reference-bank and encoder costs would still count in any future implementation.

Close this fixed recipe without MLP fallback, C tuning, altered negatives, changed thresholds, case deletion or final-set access. The useful learning is narrower: there is modest out-of-training-label pair-ranking information beyond affine cosine, but not enough reliable discrimination at the chosen positive-retention point. A later proposal would need to investigate token interaction and its actual serving cost before claiming a better action checker. Nothing further is implemented or promoted here.

[Brief](PAIR_PROBE_V1_BRIEF.md), [source-bound pair predictions](results/pair-probe-v1-predictions.json), [heads](models/pair-probe-v1-heads.json), [calibration seal](models/pair-probe-v1-calibration-freeze.json), [independent reviews](pair-probe-v1-independent-reviews.json), [code](../src/yus/pair_probe.py).
