# Music-root failure: saved-result diagnosis

Read-only research, 1 November 2026. Only the frozen teacher plan, saved scores/reviews and original fitting rows were read. No model forward, fitting, threshold sweep, original development/OOD or final access. Text interpretations below are provisional; source utterances are not reproduced. The failed candidate remains closed.

## Coverage and actual failure

GET_TRACK_INFO_MUSIC has 47 fitting rows: 18 held references, 14 positive calibration anchors and 15 positive test anchors. Fold1 excludes this root from adaptation entirely. Its training roots include news, messaging, location, recipes, timers, calls, alarms, availability and age; they are not a controlled matched music-facet curriculum. Music is present in the other folds' training sets, but those are different weights, not evidence that the held-music teacher trained on this label.

The fixed fold1 cutoff is -3.635312557220459. Music calibration accepts 13/14; test accepts 11/15 versus controls' 15/15. Calibration's rejected music pair concerns purchase price versus performer identification. All 14 calibration pairs were inspected: they already include accepted cross-facet album/performer, release/performer and track/performer pairs. A blanket cross-facet rejection explanation is therefore contradicted by saved outcomes.

All 18 references were inspected. They span artist/performer identity, album identity, track/current-playback identity, genre, cover status, instrument performer and prior/next-track referents. No reference explicitly asks duration or purchase price. Thus the bank covers broad metadata but not every observed facet. This is coverage evidence, not proof of the teacher's internal concept.

## All fifteen test positives

The following identifies frozen pair indices, semantic facets and saved mean logits. Confidence is high for explicit requested facets, lower for underspecified current-playback wording and a typo in a reference.

- 336: current track identity versus performer of a named track; accepted, 4.7561.
- 339: band lead singer versus current-playback identity; rejected, -3.7702.
- 342: track newness versus current-playback identity; accepted, 4.3657.
- 345: current-playback identity versus a typo-bearing performer query; rejected, -4.3435.
- 348: singer identity versus containing album; accepted, 2.3037.
- 351: singer versus artist identity; accepted, 4.6600.
- 354: singer names across songs versus a song's performer; accepted, 1.7119.
- 357: previous-track identity versus artist identity; accepted, 4.4830.
- 360: containing album versus performer; accepted, -1.6798.
- 363: album identity versus performer; accepted, 5.6009.
- 366: performer identity versus cover status; accepted, 4.7609.
- 369: singer identity versus album identity; accepted, -.3159.
- 372: album artists versus song performer; accepted, 5.1731.
- 375: current-track duration versus performers of previous tracks; rejected, -4.2133.
- 378: artist identity versus current-playback identity; rejected, -6.9429.

The four failures share cross-facet pairing, but so do many successes. Three involve track identification versus performer identification; one involves duration versus performer. Referents also differ (band/song, present/previous, album/song), and the typo is only one case. No single factor is isolated.

Order dependence is visible in existing scores. Pairs339,345 and375 have one directional logit above the fixed cutoff and one below; their directional gaps are approximately5.30,1.90 and4.34. Pair378 is below in both orders (gap1.72). Averaging was prospectively specified, so this does not license choosing the favorable order. It shows that a symmetric average can conceal asymmetric evidence; asymmetry alone does not prove its cause. Accepted pairs also have directional gaps.

## Root agreement versus action agreement

The root combines distinct metadata facets. Under a broad operation rubric, these can all be music-information retrieval. Under an attribute-specific rubric, identifying a performer, determining duration and identifying an album are different requested operations. Neither convention is automatically the service's correct capability boundary.

The blind sample includes pair375: both independent AI reviewers called its duration-versus-performer comparison different_action with high confidence. This judgment was sealed before training. It agrees with a facet-specific interpretation, while corpus root equality labels the pair positive. It does not establish annotation corruption, nor explain the other three rejected pairs. Music's sampled random and hard negatives were both judged different_action by both reviewers. The global14/54 flags are not a population noise estimate.

Observed: this teacher learns materially useful held-root ranking overall but sometimes separates distinctions that the positive target intentionally merges. Hypotheses: requested facet, referent mismatch, asymmetric relevance pretraining and sparse held-reference coverage could contribute. Not established: which is causal, that all four rejections are semantically desirable, or that a teacher optimized for corpus roots would support real actions. A threshold change would not resolve the target definition and is prohibited.

## One next bounded diagnostic proposal

Before student training, propose one **matched-reference sensitivity diagnostic**, using only this already-inspected fitting pool and the fixed fold1 teacher. This is a new retrospective explanatory study, not confirmation or a repaired qualification. No execution is authorized by this note.

Keep all15 anchors visible. Independently annotate all47 music rows with explicit requested facet, referent and ambiguity under a frozen codebook; freeze this annotation before additional teacher scores. For artist/performer and track-identity anchors with available references, hash-select one same-facet and one different-facet reference, using fixed lexical-overlap bins and reporting unmatched cases rather than fabricating coverage. Score both orders exactly as before; compare within-anchor mean-logit differences and order gaps. Do not fit a cutoff, substitute these results into the original test, drop duration, or claim the pairing restores qualification. Duration and other uncovered facets remain explicitly unmatched.

Prediction: if requested-facet mismatch contributes beyond generic root membership, same-facet references should systematically increase scores for the artist/track-identity failures, with a positive within-anchor difference across the eligible cohort. If this fails, that explanation weakens; one must not automatically switch to a typo, order or threshold intervention. Such a result still cannot distinguish lexical overlap perfectly, establish OOD utility or justify distillation. Target granularity must be agreed explicitly before any operational training target is endorsed; AI annotations alone cannot settle service capability semantics.

## Source binding

Paths are relative to `benchmarks/runs/teacher-qualification-v1/` unless specified. SHA256:

- plan.json: 32443137c0bbeac019b5fa45ab17e8a051f5bfe1809db4b3fdba2b6164de6f4e
- test-scores.npz: 6cc3e6d74ff8dc319e6068e46ada77da1d32d1b017b67a80371f72e7b4abf10f
- calibration-scores.npz: 01c336808dbae18ffae887da16e1e2ad094d2e7c6de237e3be40c45b2db3abe0
- calibration-sealed.json: 0f7cc6fa16825622ea3b4c951382a19d12a58864c63742762be3d1cb915d3873
- reviews-sealed.json: eeb7d0a9a179d4319ba1f6d36c6895813ea31f95277261be0ddd115044736a89
- summary.json: 505c247a4e2888a8f3c1b4964c18fe30e28eb412be598626bdd5cc04ba2296f2
- ../layer-support-v1/data/fit.json: b871d2900d033025ad05cb3e8e18a5b4936bdc725232ab5eb53676b1d762e4e7

No labels, thresholds, source partitions, model weights or outcomes were changed. No commit was made.
