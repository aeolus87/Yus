# Relative support v1: partial gains, joint target fails

The one frozen ratio gate improves some development point estimates, but **fails two of three declared targets**. It is not promoted. There is no new encoder training, pooling change, reference expansion, score fusion, retuning or final-set access.

## Plain result

On the same1,965supported requests, the ratio accepts **20more correct answers**, but also **11more wrong answers**. On848unknown requests, **53fewer slip through**, yet695still do. The improvement is insufficient for a reliable rejection system.

At the fixed calibration cutoff:

- Correct and accepted supported fraction: **88.244%→89.262%**,1734→1754requests. Gain **+1.018percentage points**, paired95%case interval **[−.153,+2.137]**. The interval includes zero.
- Accepted wrong supported fraction: **6.412%→6.972%**,126→137requests. Difference **+.560points**, interval **[−.051,+1.120]**. It fails the point-estimate nonincrease target; the interval does not establish population harm conclusively.
- Supported acceptance: **94.656%→96.234%**,1860→1891. Error conditional on acceptance: **6.774%→7.245%**.
- Request-weighted unknown acceptance: **88.208%→81.958%**,748→695of848. Difference **−6.250points**, paired case interval **[−9.437,−3.066]**.
- Equal-intent macro unknown acceptance: **90.000%→82.006%**. Difference **−7.994points**, intent-cluster interval **[−17.841,+4.797]**. This interval includes zero, limiting generalization across unknown categories.

Forced-choice classification remains **92.366%**, with all classifier choices unchanged. These are opened MTOP development results, not a change to earlier BANK/CLINC/Bitext accuracy or evidence of general competitive superiority.

![Fixed ratio and oracle diagnostic](results/relative-support-v1-results.png)

## Why it is not a successful replacement

The original useful fraction minus.005 sets the useful floor at **87.744%**. The other fixed-point targets are macro unknown acceptance<=**10%** and accepted-wrong supported fraction<=original.

- Useful floor: passes.
- Macro unknown ceiling: fails.
- Accepted-wrong nonincrease: fails.

`all_criteria_pass:false`, `no_promotion:true`.

Even an outcome-informed ratio cutoff cannot satisfy the useful-plus-unknown pair on these cases. Preserving useful>=87.744% requires at least **77.280%macro unknown acceptance**. At macro unknown acceptance<=10%, maximum useful fraction is **40.153%**, compared with cosine's **19.033%**. This is a better retrospective feasibility limit at that unknown ceiling, but far below our useful-answer target. These oracle calculations do not include the additional accepted-wrong constraint, select a deployable cutoff or establish population performance.

## Effects differ substantially by unknown action

Macro unknown acceptance for the three groups:

- Group0: **80.750%→84.472%**, worse.
- Group1: **92.333%→80.333%**, better.
- Group2: **100.000%→80.391%**, better.

`GET_INFO_RECIPES` acceptance worsens **44%→87%**, while several other unknown intents improve. `GET_CONTACT` stays79%. This is consistent with a known limitation of relative support: one unsupported action can strongly prefer its nearest supported alternative. It does not prove that mechanism for every case or that no other measurement could help.

All per-intent/group outcomes remain in the [summary](results/relative-support-v1-summary.json). A better average ranking score from the earlier audit did not guarantee a good operating point near95%known calibration retention.

## Source investigation: integrity clarified, semantics still uncertain

Before candidate scoring, we checked the17previously flagged unknown requests against their official English MTOP train/eval records. We also checked the one already-reviewed unknown case both AI reviewers considered supported under our authored capability definitions. **All18IDs, text digests, roots, first parsed intents and canonical train/eval variants match. No structural extraction error was found.** No officialtest row or reserved request was inspected.

The17retain their locked review categories:6shared context-missing,8shared ambiguous-action and3review disagreements. Source parses reveal the annotators' intended roots, including adding a participant to an existing call, event queries, timer extension and compound timer requests. They do not supply missing context to the model or make an utterance-only interpretation certain.

The extra recipe-instruction case is annotated `GET_INFO_RECIPES` but fits a broad reading of the authored `GET_RECIPES` capability. That documents a difference between **corpus root-label membership** and the provisional operational capability contract. It is not established source-label corruption. We did not change the contract to force agreement, relabel the case or delete it.

The review escalation is **carried forward**, not declared resolved through AI certainty. The authorized follow-up is a retrospective unchanged-root-label diagnostic, not confirmation of real-world capability routing or a validated human label audit. [Source clarification](relative-support-v1-source-clarification.json) publishes hashes, annotation types and provisional status; raw source text/parses stay local.

Data derives from the [official MTOP archive](https://dl.fbaipublicfiles.com/mtop/mtop.zip), CC BY-SA4.0; source SHA256 `0c086500aed2ed48d3df383c91664b152e4a46e2adef6a635fa16d508ebaec0b`. The inherited source split/canonical exclusions are documented in [layer support v1](LAYER_SUPPORT_V1.md).

## Frozen execution

Code/input/clarification/protocol committed **53ddc4b** before ratio calibration. Calibration seal committed **d59296c** before candidate frontier/fixed-point evaluation.

One unfiltered score: `d_other/max(d_same,1e−12)`, unit-vector Euclidean distances from unchanged float32 block6features. “Same” means the original raw-h classifier's predicted class, never query gold. Same/other reference search uses the original1,539fitting examples, first-row tie-breaking, unchanged instruction and pooling. No density filtering, alternate ratio, fusion or model change.

On the same1,940known calibration rows, use the lower5%quantile (`method=lower`), accept>=cutoff. Ratio cutoff **.8917514681816101**, accepting **1844/1940**. Original cosine cutoff **.6891077160835266** remains unchanged and also accepts1844/1940calibration rows. Zero same-class calibration distances:0. No unknown outcome chose either cutoff.

Full original-label development benchmark remains primary:1,965known/848unknown. The fixed point and complete whole-tied-score oracle are both reported, including failures. No threshold was adjusted after evaluation. No further candidate was run.

## Conditional uncertainty and review slices

Two thousand class-stratified paired case bootstrap draws seed20261120; canonical requests are unique. Two thousand paired unknown-intent-cluster draws seed20261121. These intervals are conditional on the fixed model, fitting bank, selected task and cutoffs; they are not confirmation or independent training-seed evidence.

One thousand paired calibration-row resamples seed20261122 change thresholds only, holding references, head and development scores fixed. Difference2.5/50/97.5percentiles:

- Useful: **[−.051,+.967,+1.985]points**.
- Macro unknown acceptance: **[−11.152,−7.944,−4.709]points**.
- Accepted-wrong supported fraction: **[+.153,+.509,+.712]points**.

These are threshold-sampling sensitivity ranges, not fresh confidence intervals, and do not include fitting-reference or semantic-label uncertainty.

Predeclared secondary slices from the earlier provisional AI review:

- 82 both-unsupported unknowns: acceptance **70/82→64/82** (85.366%→78.049%).
- 17 flagged unknowns: **17/17→16/17**.
- 1 both-supported-but-annotated-unknown case: **1/1→1/1**.

The review-selected slices are not independent, human-validated or representative of all unknown requests. They do not replace the full benchmark or rescue primary failure. All original cases, labels and reviews are preserved.

## Verification and cost

**56software tests pass**, including classifier-conditioned reference selection, finite zero-distance handling and deterministic ties. Before scoring, the independent verifier checked all18source records/canonical variants and then independently replayed all1,940calibration predictions, neighbor indices, distances/ratios and cutoff/counts exactly.

After scoring it independently verified all2,813source-bound decisions, unchanged classes, ratio replay, all metrics, per-intent/group outcomes, case/intent bootstrap, calibration sensitivity, whole-tie frontier/oracle and exact82/17/1slice membership. No mismatch was found. Independent researcher interpretation also rejects promotion and notes category heterogeneity. [Reviews](relative-support-v1-independent-reviews.json).

Recorded clarification/freeze/calibration/evaluation root CPU totals **4.424353seconds**. This excludes interpreter/import startup, independent verification, AI reasoning, tests, plotting/reporting and human effort; it is not serving latency or total workflow cost. No encoder forward, new neural parameters, model-size reduction or full-handler timing result is claimed.

## Decision

Close this candidate. Relative class support carries additional useful information, and this fixed point improves some measurements on these cases. It still admits most unsupported requests and accepts more supported mistakes. Neither this scalar's operating point nor its oracle reaches the declared joint goal.

No retuning, fusion, training, promotion, case deletion or final-set access. A future proposal could investigate learned same-action versus different-action comparison with a frozen encoder, but it requires its own label-noise controls, label-group validation, fixed design and cost budget. That hypothesis was not tested here. The unresolved capability/context distinctions must remain explicit rather than being hidden behind benchmark averages.

[Brief](RELATIVE_SUPPORT_V1_BRIEF.md), [source clarification](relative-support-v1-source-clarification.json), [code/input freeze](models/relative-support-v1-freeze.json), [calibration seal](models/relative-support-v1-calibration-freeze.json), [summary](results/relative-support-v1-summary.json), [source-bound predictions](results/relative-support-v1/predictions.json), [implementation](../src/yus/relative_support.py), [plot reproducer](../scripts/plot_relative_support_v1.py).
