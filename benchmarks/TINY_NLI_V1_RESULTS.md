# Tiny entailment qualification: closed at development

1 November 2026. **Do not promote this candidate.** The pinned 12,750,594-parameter task-trained entailment model failed the prospective development quality and measured latency gates. No training or model/template/threshold rescue was performed. Neither the fresh 300 confirmation cases nor the old 100 regression cases received model inference in this experiment.

## Matched development results

Both models scored the same 40 existing AI-authored cases, with 20 supported requests and 20 unsupported requests. The same coverage-first calibration rule selected the second-smallest of all 20 supported top scores. Ties still abstain. These are development engineering measurements, not new held-out accuracy estimates.

- Original MiniLM cosine: 18/20 forced correct, 18/20 correct accepted, 1/20 supported wrong accepted, 1 supported abstention; 17/20 unsupported accepted.
- Tiny entailment: 11/20 forced correct, 11/20 correct accepted, 8/20 supported wrong accepted, 1 supported abstention; 19/20 unsupported accepted.
- Candidate required at least 18 forced correct, 17 useful decisions, at most 1 wrong supported acceptance and at most 1 unsupported acceptance. It failed all four quality conditions. Both models returned zero runtime errors and passed the ID/order/changed-text/length fixtures.

The original public MiniLM profile remains unchanged. Its older acceptance result used a different conservative refusal rule. Do not compare that historical 13/80 useful acceptance directly with these new 18/20 development results and call it a model improvement. Here both backends used the identical new policy; neither solved unsupported-action rejection.

## Size, time and memory

- Candidate: 12,750,594 parameters; 51,002,376 live FP32 parameter bytes; 25,513,196 serialized source-weight bytes. MiniLM: 22,713,216 parameters; 90,852,864 live parameter bytes; 90,868,376 serialized bytes. This is about 44% fewer parameters/live weight bytes, not greater measured accuracy.
- Recorded full-handler p95: candidate 103.874 ms, MiniLM 8.214 ms, 40 observations each. Candidate median 7.420 ms, MiniLM median 5.227 ms. The candidate missed the predeclared 20 ms p95 gate.
- Important timing limit: the candidate's first eight development calls were the slow observations (44–132 ms), including newly encountered batch/sequence shapes after one artificial first call. These were not excluded. This is not a clean estimate of fully shape-warmed steady-state latency. Later cache-cleared supported calls had p95 8.609 ms for the candidate and 15.202 ms for MiniLM, 20 observations each. These later calls are a separate declared measurement, not replacement evidence for the failed first-pass gate.
- Fresh-process peak RSS: candidate 610,844,672 bytes; MiniLM 598,228,992 bytes. Both passed the 1 GB process limit. Smaller weights did not imply lower measured whole-process peak memory. Separate MPS allocation views and every raw timing are in the records; they are not added to RSS.
- Model load plus artificial first decision: candidate 0.998 s, MiniLM 1.631 s. This excludes interpreter startup and source/token/hash checks. Different attention implementations are disclosed: candidate eager; unchanged baseline SDPA. No latency conclusion isolates architecture from attention choice or shape warmup.

## What the evidence says

The adapter's artificial-input smoke reproduced the native model logits exactly (maximum difference 0.0), with pinned entailment=0/not-entailment=1, request-first pairs, the frozen action hypothesis, and all supplied pairs scored. Every saved candidate score is the difference of those two native logits. Passing this integration check does not establish semantic validity.

The candidate made ranking errors before refusal policy could help. For example, it routed an incorrect apartment number to shipment tracking, and a pre-purchase dishwasher-safety question to tracking. A scalar refusal threshold cannot make those incorrect rankings correct. The coverage-first rule also admitted almost all unsupported requests; it does not learn absence. These results reject this checkpoint/template for our present task. They do not prove all entailment methods fail, identify a universally best template, or show that a custom model cannot improve.

The practical next prerequisite is task-matched evidence: descriptions that express executable outcomes, supported and omitted-action examples, and trustworthy labels. Compression or another cutoff is not a remedy demonstrated by this run. No further model experiment is automatically started.

## Execution and evidence

The independently authored 300-case confirmation set was blind-reviewed by a separate AI reviewer before any forward. One request was clarified to explicitly say its parcel had dispatched; original packet/review and clarification remain preserved. Final review agrees on all 300 intended labels. Exact normalized request and option-description overlap with the old 140 is zero; shared operation taxonomy, authored phrasing, and AI authorship limit independence. These are not human gold or natural-user validation.

Initial freeze commit `0288d50` preceded a bookkeeping exception: the time-budget function called `.get` on a list artifact. This happened before model loading or any forward. Commit `cbb3bfb` records the incident, filters dictionary records, preserves the initial freeze/error and explicitly reseals the code. Data, candidate, template and calibration/gates did not change. The artificial smoke and both development runs then completed once in separate processes. This mechanical restart is disclosed rather than hidden.

Machine evidence is in `benchmarks/runs/tiny-nli-v1/`: frozen data/review/token bindings, artificial smoke, raw development scores/native logits, individual handler and changed-option timings, resources, failure archive, and `calibration.json` declaring `candidate_eligible=false`, `profiles={}`, `confirmation_opened=false`. No promotable profile was exported. The previous runtime/profile was not replaced. 95 unit tests pass. Independent saved-result arithmetic verification accompanies these artifacts; its reviewer authored the confirmation cohort and is independent of the implementation, not independent of all data creation.
