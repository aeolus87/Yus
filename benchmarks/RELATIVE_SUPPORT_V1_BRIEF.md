# Relative support v1: one retrospective operating-point test

## Source clarification before candidate scoring

Verify the17previously flagged unknown requests against their official MTOP English train/eval source records, plus the one already-reviewed unknown request both AI reviewers judged supported. Check original ID/text digest/root/first parsed intent and canonical train/eval parse variants. Do not read officialtest rows or reserved cases. Store raw evidence locally and publish hashes/annotation types only.

Source consistency establishes annotator intent, not that utterance-only meaning is recoverable. Keep all original labels, judgments and cases. Categorize the17from their locked prior review:6shared context-missing,8shared ambiguous-action,3review disagreements. Carry semantic uncertainty explicitly. The additional recipe-instruction case illustrates authored capability versus corpus-root overlap, not proven source-label corruption. No new review claims human validity.

Proceed only if source integrity has no structural defect, and only as a retrospective **corpus root-label membership** diagnostic. Unresolved review flags are carried, not silently cleared. This is not confirmation of real-world capability support.

## Frozen candidate and sequence

Exactly one candidate: unfiltered `d_other/max(d_same,1e−12)` versus original nearest-fit cosine. Same original MiniLM block6 caches,18-class raw-feature classifier, instruction, pooling, fitting bank and all1,965ID/848OOD development requests. No encoder forward, training, new reference examples, density filter, ratio variant, fusion, alternate retention or case deletion.

Normalize float32 features exactly as audited. Unit-vector distance `sqrt(max(0,2−2cosine))`. Same class means the unchanged raw-head prediction; gold labels only label fitting references and evaluation outcomes. Nearest ties choose first fitting-row index. Stop on nonfinite scores or cosine outside[−1−1e−5,1+1e−5]. Replay saved development ratios to1e−6 and exact classifier choices.

Commit code/input/clarification freeze before calibrating. Compute one ratio cutoff from the same1,940known calibration requests: lower5%quantile, `method=lower`, accept>=cutoff. Seal/commit calibration before opening the candidate development frontier or operating point. No calibration truth selects a distance component, and no unknown data sets the cutoff.

Then evaluate the fixed cutoff and the complete whole-tie candidate frontier. Primary engineering targets, carried from the prior audit: useful>=original−.005, macro unknown acceptance<=.10, and accepted-wrong supported fraction<=original. Report all full-cohort outcomes and continuous differences even if these targets fail. Oracle feasibility cannot select a deployment cutoff or rescue the fixed point. Stop after this one diagnostic regardless of outcome; if the oracle is infeasible, no threshold on this score can meet that target on these cases.

The oracle frontier tests only the useful-plus-macro-OOD pair, not the extra accepted-wrong constraint. Its feasibility is necessary, not sufficient, for all three fixed-point targets.

## Outputs and interpretation

Report useful, coverage, accepted mistakes/conditional error, micro/macro unknown acceptance and every unknown intent/group. Paired class-stratified canonical-case bootstrap2,000 seed20261120 for useful, accepted mistakes and micro OOD; paired intent-cluster2,000 seed20261121 for macro OOD. Intervals are conditional on fixed model, cutoffs and source, not confirmation.

Paired calibration-row resampling1,000 seed20261122, thresholds only; fitting bank/head/development requests fixed. Report useful/macro-OOD/accepted-wrong effect percentiles as sensitivity, not fresh confidence intervals.

Secondary slices fixed before scoring:82previous AI-both-unsupported,17flagged and1AI-both-supported unknown sample. They are provisional, review-selected diagnostics, not independent evidence, corrected labels, full-population rates or a way to rescue primary failure.

One-hour cumulative root-stage CPU ceiling, excluding imports, independent verification and reporting. No latency/size improvement claim; no model/default change. No ratio threshold or oracle setting other than the declared one. Preserve original benchmark and final reserves. Even a favorable development result cannot promote this gate or authorize confirmation/training in this run.

Independent verifier audits source clarification and code before freezing, all calibration scores/cutoff before development scoring, then all decisions, effects, ties/frontier, sensitivities and slices. Researcher interprets separately. Roles share host/filesystem; prior AI reviews are not human ground truth.
