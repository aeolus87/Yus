# Support audit v1: cutoff failure, relative-support lead, review escalation

The declared audit is complete. **The current cosine score cannot meet the specified useful-answer/unknown-rejection tradeoff on these development cases, even with an outcome-informed cutoff.** A relative class-support measurement contains additional ranking information, but no ratio gate was fitted, calibrated, deployed or confirmed.

The blinded review flags **17/100 sampled unknown requests** for ambiguity, missing context or reviewer disagreement. This crosses the frozen10-case escalation threshold. **Close the audit with review escalation; keep every original label/result and all reserved data untouched.** No encoder training, pooling change, compression or promotion follows.

## Plain explanation

Our existing gate asks how close a request is to any familiar example. We inspected whether turning that gate stricter could repair the failure without sacrificing most valid answers. On these already opened cases it cannot: keeping unsupported requests accepted at10%or less would leave only about19of100valid requests correctly answered and accepted.

We also measured whether support for the classifier's chosen category is stronger than support for competing categories. This contains a better signal than overall closeness. It is a reason to investigate one later hypothesis, not evidence that an actual replacement gate works.

The reviews suggest much of the unsupported-action problem is real under our authored definitions: both reviewers judged82of100sampled unknown requests unsupported. The17flagged requests still require attention. AI review is provisional; this is not a human-validated label audit or permission to delete difficult cases.

![Existing-score frontier and descriptive ranking](results/support-audit-v1-results.png)

## Frozen scope and provenance

Exactly the **original frozen MiniLM block6** representation and unchanged18-intent MTOP logistic head, fitting bank, mean pooling and instruction. No secondary checkpoint/layer, encoder forward, head fit, pooling ablation, invented negatives, new reference examples, ratio cutoff, density filter or score fusion.

Inputs are the already opened layer-support-v1 caches:1,539fitting references,1,940known calibration requests,1,965development-ID requests and848development-unknown requests across10intents/3groups. Original classifier accuracy remains92.366%, useful fraction88.244%, accepted-wrong supported fraction6.412% and original macro unknown acceptance90.000%. This is a new-task development audit, not a regression measurement against earlier BANK/CLINC/Bitext numbers.

Data provenance: [official MTOP archive](https://dl.fbaipublicfiles.com/mtop/mtop.zip), CC BY-SA4.0, with the root-classification adaptation and source hashes documented in [layer support v1](LAYER_SUPPORT_V1.md). Raw source requests are not redistributed in this audit archive.

Code, brief, authored capability contract and source seals committed **494dccb** before sampling/numeric measurement. Opaque sample seal committed **e4de7d1**. Both140-case phase-one reviews were locked and committed **38f5dc3 before any annotation/model/neighbor reveal**. Original source chains, feature files, raw-logit predictions, score vectors and tokenizer metadata are hash-bound. Final-unknown groups and officialtest remain unencoded; they were not provided to reviewers.

## 1. A stricter cosine cutoff is insufficient

The full empirical frontier accepts whole tied-score groups under the original `score>=cutoff` rule, including accept-none/all. The frozen engineering feasibility target is useful fraction>=original−.005 (**87.744%**) and macro unknown acceptance<=**10%**. It is not a deployment guarantee.

- No existing-cosine cutoff achieves both conditions.
- Preserving useful>=87.744% requires at least **89.100% macro unknown acceptance** on these cases.
- At macro unknown acceptance<=10%, maximum useful fraction is **19.033%**.

These are outcome-informed **retrospective development limits for this scalar score**, not deployable cutoffs or proof that the encoder lacks useful information. A different monotonic rescaling cannot repair this ordering, but other measurements of the same vectors can contain different information.

The fixed calibration-derived retention grid also exposes the cost. Targeting50%calibration retention produces **48.142% useful /44.143% macro unknown acceptance** on development;70%produces **68.041%/63.200%**;80% **76.489%/74.220%**;90% **84.173%/84.196%**;95% **88.244%/90.000%**;99% **91.705%/97.500%**. Actual calibration/development retention and accepted mistakes are preserved in the summary. No grid point was selected for deployment.

## 2. Relative class support carries a lead

One cached similarity pass records the nearest fitting example overall, the nearest example belonging to the unchanged classifier's predicted class, and the nearest competing-class example. Distances are unit-vector Euclidean `sqrt(max(0,2−2cosine))`; ratio is `d_other/max(d_same,1e−12)`, with deterministic first-row tie-breaking. No zero same-class distance occurred. This is an **unfiltered descriptive adaptation**, not the original density-filtered Trust Score method.

Macro support AUROC, averaging unknown intents equally:

- Original max cosine: **.57091**.
- Negative predicted-class distance: **.60089**.
- Relative same/other-class support ratio: **.72854**.

In plain terms, drawing an unknown intent uniformly, then a request from it and a known request, the ratio places the known request higher about73%of the time versus57%for cosine, with half-credit for tied scores. **This is pairwise ranking, not classification accuracy, accepted-answer accuracy or an unknown-rejection rate.**

Request-weighted support AUROC is **.59259/.62212/.73502**, respectively. Ratio-minus-cosine macro gain is **+.15763**. Group gains **+.06204/+.17193/+.27078** are all positive, satisfying the frozen descriptive screen (overall>=.05and every group positive). No confidence interval or confirmatory significance claim is attached to this development screen.

Known-correct versus known-wrong AUROC is **.68789/.70668/.79082**, a separate target. Correct-known versus unknown AUROC is **.60701/.63782/.75687**. Improved supported-error ranking is not itself improved unknown detection; both targets are reported explicitly.

The ratio is heterogeneous. `SET_AVAILABLE` remains near chance (AUROC .50962), while `GET_INFO_RECIPES` ranks worse than with cosine (.68732versus.90919). A favorable average cannot establish a useful operating tradeoff near95%supported retention. **No ratio threshold or ratio frontier was evaluated in this audit.** That would be a separately declared candidate study, not an unreported rescue.

## 3. Local support and reference coverage

Nearest-neighbor/classifier agreement is **85.069%** for1,815correct-supported cases, **50.667%** for150wrong-supported cases, and **56.604%** for848unknown cases. Agreement is not proof of membership: an unsupported request can still prefer the same supported alternative as the classifier.

Unknown requests use285distinct nearest references. The top10references attract **24.057%** of unknown requests. Without a matched supported-request concentration analysis, this does not establish pathological hubness or a cause of rejection failure.

Fitting coverage is uneven:37GET_AGE,47GET_TRACK_INFO_MUSIC,52SET_UNAVAILABLE,53SNOOZE_ALARM,69GET_EMPLOYER,90QUESTION_NEWS,91UPDATE_REMINDER_DATE_TIME, and100for the remaining11classes. Counts, the100-reference cap and the imperfect fixed head are confounds to causal claims about representation information. We did not expand the bank or refit the classifier.

## 4. Blinded review and the escalation result

The frozen sample has10hash-selected requests per development-unknown intent,20known-ID classifier errors and20known-ID correct requests. All140receive opaque IDs and a separate hashed order. Fresh-context reviewers initially read only requests and the18-capability contract. They did not receive source strata, annotations, model choices, scores or neighbors. The contract is an authored operational interpretation of known label names, **not official MTOP capability definitions**.

Both phase-one judgment files were sealed before either reviewer received annotation/model/neighbor evidence. Phase2preserves phase1and records action mismatch, topic-only matches, context concerns and possible contract conflicts. No phase-one judgment was changed. Both reviewers completed140cases in each phase.

Unknown stratum,100cases:

- ReviewerA:84unsupported,9ambiguous,6context-missing,1supported.
- ReviewerB:83unsupported,9ambiguous,7context-missing,1supported.
- **82unsupported by both;1supported by both;3category disagreements.**
- The union of ambiguous/context-missing from either reviewer or category disagreement flags **17cases**, counted once each. The frozen threshold is>=10, so **review escalation triggers**.

Known-error stratum: both reviewers judge16supported/4ambiguous, no category disagreement;4flagged. Known-correct stratum:18supported/2ambiguous, no disagreement;2flagged. These deliberately enriched20-case strata must not be pooled with unknowns or used to estimate overall error/ambiguity prevalence.

The17unknown flags span8intents. This is a balanced-per-intent sample, not a population estimate of bad annotations. Missing context does not imply an incorrect label. Both reviewers report no explicit systematic capability-rule contradictions in phase2, so the root adjudication has no shared two-case rule claims to confirm or dismiss. The absence of such contradictions does not cancel the separate17-case escalation.

Post-reveal flags differ between reviewers and remain diagnostic judgments. Their agreement, or a “topic-only” tag, does not prove a semantic mechanism. Both are AI reviewers with potentially correlated limitations, not validated human annotators. Fresh contexts and instructions support procedural blinding; shared filesystem access is not a security boundary, and file hashes alone cannot prove complete absence of prior exposure.

All original annotations and benchmark outcomes remain unchanged. Full text, neighbors, requested-action descriptions and reviewer rationales stay local; [public review summary](results/support-audit-v1-review-summary.json) contains aggregates and opaque structured judgments only.

## 5. Input/pooling finding remains a hypothesis

The prior tokenizer-only check establishes11instruction tokens plus2special tokens and median21total fitting tokens. Instruction positions occupy52.38%of the median pooling denominator, instruction+specials61.90%. Contextual states can encode request information, so those are not percentages of semantic influence. This audit preserves pooling and does not test a prompt-removal fix or causal hidden-state decomposition. [Prior verified research](../research/YUS_PRE_AUDIT_RESEARCH_VERIFICATION.md).

## Verification, cost and disposition

**54software tests passed**, including whole-tie frontier/boundary and macro-weighting checks. Numeric verifier independently replayed original logits/classes, exact cosine scores (maximum error0), deterministic neighbors, distances/ratios, all measurement fields/AUROCs, calibrated grid, tied-group frontier/oracle and reference reuse. It reconstructed exact140-case membership and checked that the blind packet contains only declared IDs/text.

After review it verified all phase1/phase2schemas, hashes, coverage, immutable judgments, reveal/source/neighbor bindings, escalation union, empty contradiction claims/adjudication and public aggregation. No mismatch was found. Separate researcher interpretation identifies the ratio as a later hypothesis while warning that AUROC does not establish high-retention performance. [Independent reviews](support-audit-v1-independent-reviews.json).

Recorded root-stage CPU totals **4.843528seconds**, below the one-hour cumulative ceiling. This excludes interpreter/import startup, AI reasoning, independent verification, tests, reporting/plotting and human effort; it is not total workflow or serving latency. No encoder forward, serving benchmark, model-size reduction or default change occurred.

The audit stops here. Flags: **oracle infeasible; ratio descriptive screen positive; review escalation true; systematic contract contradiction false**. Resolve or explicitly validate the flagged task-definition/context uncertainty before a consequential detector/confirmation study. Preserve every difficult case and the complete original benchmark. Do not train, promote a ratio gate or inspect the final groups to rescue the result. A later frozen ratio study may be justified, but its operating frontier, calibration and fresh performance remain untested.

[Protocol](SUPPORT_AUDIT_V1_BRIEF.md), [capability contract](support-audit-v1-capabilities.json), [code/input freeze](models/support-audit-v1-freeze.json), [sample seal](models/support-audit-v1-sample-freeze.json), [locked review seal](models/support-audit-v1-phase1-freeze.json), [numeric summary](results/support-audit-v1-numeric-summary.json), [source-bound measurements](results/support-audit-v1/measurements.json), [adjudication](support-audit-v1-adjudication.json), [implementation](../src/yus/support_audit.py), [plot reproducer](../scripts/plot_support_audit_v1.py).
