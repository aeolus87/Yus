# Music-root failure: independent saved-artifact challenge

1 November 2026. Read-only diagnosis of the frozen teacher-qualification artifacts. No model forward, fitting, threshold search, new partition or protected-final access. Raw utterances are deliberately omitted; source IDs permit local replay. The original numeric qualification remains failed.

## Verified observations

GET_TRACK_INFO_MUSIC is held out of fold1 teacher adaptation. Its permitted endpoints comprise18 references,14 positive calibration anchors and15 test anchors. Its18 references span performer, track identification, album, genre, instrument, version and sequence/context facets. Thus a reference bank exists, but the scored task uses exactly one hash-selected positive per anchor: it does not measure coverage by the whole bank.

The frozen fold1 teacher cutoff is **−3.635312557220459**, derived from154 pooled positive calibration scores, not this root alone. Music calibration retains **13/14**; test retains **11/15**. Controls retain15/15 test positives. One test pair changes root retention by6.667 percentage points. The small count makes diagnosis uncertain, but does not excuse the prespecified80%/control-minus10-point failure.

Four rejected positives, with averaged-score minus frozen cutoff:

- `mtop-en-train-00265`: **−.134850**; reference `mtop-en-train-12462`.
- `mtop-en-train-03038`: **−.708172**; reference `mtop-en-train-12767`.
- `mtop-en-train-14051`: **−.577960**; reference `mtop-en-train-10248`.
- `mtop-en-eval-00632`: **−3.307566**; reference `mtop-en-train-12462`.

The first three rejected pairs each have one directional logit above the cutoff and one below. The fourth is below in both directions. All eleven accepted pairs are above in both directions. This local association shows order sensitivity matters to the averaged operating point; it does not justify choosing a favorable direction or establish why the model is order-sensitive. Raw-order training and relevance pretraining are plausible contributors, untested here.

There are three distinct references among the four failures. The reference shared by two failures appears in one music calibration pair that passes. The typo-bearing reference appears in two calibration pairs, one passing and one failing. The remaining failed reference appears in no music calibration pair. Thus neither a universally defective reference nor exclusively bad queries explains the saved observations. The typo is visible, but typo causality is not demonstrated.

At the unchanged cutoff the music root accepts **3/15 random negatives** and **8/15 hard negatives**. Its random/hard AUROCs are **.94222/.75111**. Among the four rejected-positive anchors, three have at least one accepted negative: one random-negative acceptance and two hard-negative acceptances. Therefore a purely conservative query-level detector explanation is incomplete. The score can reject the selected same-root pair while accepting a selected different-root pair for the same query.

The root's test-positive median is2.30373, versus calibration-positive median−.39247. Its test minimum is−6.94288 versus calibration minimum−6.79923. This is not evidence for a simple global downward location shift of music test scores. Small tail counts, changed references and heterogeneous facets remain possible explanations. Pooled95% calibration protects neither this root nor individual facets; the observed13/14 versus11/15 is not a diagnosed calibration bug or proof of population miscalibration.

## The root/action gap is visible, but incompletely measured

The blinded positive for this root is the failed pair anchored at `mtop-en-train-14051`. Both reviewers called it different_action despite its same-root target: a duration-information request versus performer-information retrieval. Both are grouped within the music-information corpus root. The sampled random and hard negatives for this root were both judged different_action by both reviewers. This supports distinguishing corpus grouping from the narrower operational rubric. It does not establish human-validated error or imply that all four failures should be relabeled.

Other accepted positive pairs also cross facets, including performer/album and identification/performer combinations. The teacher therefore does not simply enforce an internally consistent fine-grained facet taxonomy. Conversely, contextual or underspecified phrases can be reasonable members of this corpus root while being inadequate standalone capability descriptions. No score can recover missing context with certainty.

The14 flags across54 sampled pairs are provisional AI semantic discordance/uncertainty, not a music-root noise rate. Root labels remain the declared primary target; changing to a same-operation target requires explicit supervision and validation rather than post-result exceptions. A music exception, category cutoff or favorable-order rule would reopen a closed experiment.

## What is not identified

- **Reference-specific versus query-wide failure:** each query has one scored positive. Unscored alternatives cannot be inferred from semantic appearance, cosine or another query's success with a reference.
- **Facet mismatch versus reference wording:** facet, context, typo, query and pair order vary together. Four examples cannot separate them causally.
- **Calibration versus score ranking:** the global cutoff exposes a tail failure, but changing it would also change negative acceptance. No threshold repair is tested or recommended.
- **Transfer versus capacity:** the root never trained the teacher. The model might lack transferable distinctions, use inappropriate relevance priors, or fit other roots unevenly. Saved scores do not distinguish these mechanisms.

## One minimal falsifiable follow-up proposal

If separately authorized, freeze **one complete15-anchor×18-existing-music-reference matrix** under the unchanged fold1 teacher and both-order average:270 pairs, including the15 already scored. Keep the current cutoff, weights, tokenizer, input format and all endpoints fixed. No additional references, examples, model fitting, threshold selection or final access. Independently assign text-only provisional facet/context tags before revealing new scores; preserve ambiguity and do not redefine corpus targets.

The diagnostic question is whether the four anchors are rejected across the available same-root bank or whether rejection depends on the selected reference. Predeclare counts for each anchor: references above the old cutoff, score range, directional disagreement, and facet-tag agreement. Report the same quantities for all eleven formerly accepted anchors as controls. Reproduce the15 original cells numerically before interpreting additional cells.

If an anchor has some passing references, its observed failure is not invariant across this fixed bank. If all18 fail, that weakens the hypothesis that selecting another existing music reference would rescue it, but still does not establish irrecoverable representation loss. Compare facet-consistent versus facet-crossing cells descriptively; the grid is not randomized and cannot establish facet causality.

Do **not** promote max-over-references acceptance: maximizing across18 comparisons changes the multiple-comparison and false-acceptance problem. Existing30 music-anchor negative pairs can remain a fixed contextual comparison, but they do not estimate the false-acceptance cost of a new retrieval/aggregation policy. This matrix is a reference-dependence diagnostic only, not a repaired gate, additional teacher candidate or passed qualification. Stop after it and retain the original failed result regardless of what the matrix shows.

Evidence: frozen `teacher-qualification-v1/{plan.json,calibration-sealed.json,calibration-scores.npz,test-scores.npz}`, source-bound fitting rows and locked blind reviews; public summaries in [teacher qualification v1](../benchmarks/TEACHER_QUALIFICATION_V1.md). All numbers above were independently recomputed from saved arrays, without new neural inference.
