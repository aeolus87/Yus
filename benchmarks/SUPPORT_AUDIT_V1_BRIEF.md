# Support audit v1: measurement and blinded review only

Exactly original frozen MiniLM block6 on the opened MTOP development task. Keep the head, input, pooling, fitting bank and original cutoff unchanged. No new model/encoder inference, fitting, pooling ablation, new gate or promotion. Final-unknown requests and officialtest stay unencoded and unavailable to reviewers.

## Before reading cases

Freeze this brief, implementation, authored18-capability contract and exact source bindings in Git. Capability definitions come from supported label names only, not selected example texts, held-out definitions or model predictions; they are provisional authored interpretations, not official ground truth.

Freeze hash sampling:10requests per development-unknown root label,20known-ID classifier errors,20known-ID classifier-correct requests. Sort within each stratum by SHA256(`yus-support-audit-v1|sample|`+sourceid). Stop if any stratum is undersized rather than repairing selection. Assign opaque ids SHA256(`yus-support-audit-v1|opaque|`+sourceid)[:20], sort all140cases by SHA256(`yus-support-audit-v1|order|`+opaqueid). The blind packet contains only opaqueid/text and the supported capability contract. No sourceid, source stratum, annotation, parse, score, model choice or neighbors.

Two fresh-context AI reviewers read only those packets and write separate140-case JSON judgments. Phase1 categories: supported/unsupported/ambiguous/context_missing, requested action, supported label(s) if relevant, rationale, confidence. Seal both files/hashes before revealing any annotations/model evidence; do not read one review while the other is pending. AI agreement is provisional, not human validation. Retain disagreements and never relabel the primary benchmark.

After both phase1 seals, reveal the original annotation, model choice, original acceptance, closest fitting example, closest same-predicted-class example and closest competing-class example. Reviewers retain their original judgments and record model/neighbor action mismatch, missing context, annotation disagreement and any explicit contradiction in a capability rule. They must not edit phase1. A systematic contract contradiction requires both reviewers independently naming the same capability rule and at least2distinct supporting cases with explanations, followed by root checking that the quoted rule actually conflicts. Otherwise report unadjudicated disagreement.

## Numeric audit

Strictly bind fitting/calibration/development arrays and rows, source result, head/calibration/feature seals and pre-audit tokenizer metadata. Recompute raw-h logits and require original classifications. Use existing original block6 cosine scores/cutoff for all operating-point and ranking metrics. Replay max cosine from one chunk64 cached-similarity pass within1e-5; record any numerical deviations without changing original decisions.

Normalize float32 cached vectors as in original scoring. Unit-vector Euclidean distance is sqrt(max(0,2−2cosine)); stop for nonfinite values or cosine outside[−1−1e−5,1+1e−5]. Same/other class means the unchanged classifier's prediction, never gold. Unfiltered descriptive ratio `d_other/max(d_same,1e−12)`, with zero-denominator counts. Neighbor ties choose first fitting-row index. No density filtering, k search, ratio cutoff or fusion. Absolute and relative support remain separate.

Compute support AUROC (known positive, unknown negative), equally weighted per-unknown-intent macro AUROC, per3group macro AUROC; supported-correct versus supported-wrong AUROC separately, plus correct-known versus unknown as a labeled diagnostic. Scores compared descriptively are original max cosine, negative predicted-class distance, and the ratio; none becomes a gate.

Show unchanged cutoff and calibration-derived retention grid[.50,.70,.80,.90,.95,.99], using lower(1−retention)quantiles and >=acceptance. Report actual calibration/development-ID retention, correct-and-accepted fraction, accepted-wrong fraction, conditional accepted-error rate, OODmicro/macro/pergroup. No development-selected deployment cutoff.

Compute the complete empirical frontier over whole tied-score groups under>=, including accept-none and accept-all. Retrospective feasibility screen: is there any existing-cosine cutoff with supported useful fraction>=original useful−.005 AND macro unknown acceptance<=.10? This10%unknown ceiling and.5point useful allowance are fixed engineering targets, not guarantees. Report the minimum achievable empirical macro OOD at that useful floor even if infeasible, and the maximum useful fraction attainable at the10%unknown ceiling. Any cutoff is an oracle development diagnostic, not a new deployed threshold.

Record per-class fitting counts, neighbor/classifier agreement, top10reference reuse, number of distinct references attracting unknowns and unknown concentration in top10. Summarize all measurements separately for correct-supported, wrong-supported and unknown requests. A reused reference or favorable ratio does not establish a causal mechanism.

## Fixed audit flags and stop

- Integrity failure stops interpretation.
- Unknown review escalation if >=10of100unknown samples are flagged by either reviewer as ambiguous/context_missing OR reviewers disagree on phase1category. Also escalate any adjudicated systematic contract contradiction. This is a balanced-per-intent sample and an engineering threshold, not a population ambiguity estimate. Keep the20known-error and20known-correct strata separate.
- Existing-score calibration investigation is only suggested by oracle feasibility, not validated by it.
- A later local-support hypothesis is only eligible for consideration if the ratio's ID/OOD macro AUROC exceeds max-cosine by>=.05 AND every unknown-group macro AUROC difference is positive. This is a development evidence screen, not a detector win or significance guarantee. If it only ranks known mistakes better, close the OOD interpretation.
- If evidence is mixed or no screen passes, mark inconclusive/stop; do not infer absence of representation information or automatically train.

Stop after audit and report regardless of flags. One-hour total cached-computation CPU ceiling across root audit stages (not AI reasoning time, independent verification or report work). No additional encoders/layers, thresholds, reference-bank expansion or invented negatives. Independent numeric verifier must replay source-bound arrays, measurements, frontier/ties and review aggregation. Raw text, neighbor evidence and full reviewer rationales stay local; publish source hashes, aggregate findings and opaque structured judgments only.
