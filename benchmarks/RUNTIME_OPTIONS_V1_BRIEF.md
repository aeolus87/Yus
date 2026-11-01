# Runtime options v1: one usable local routing prototype and one acceptance attempt

User authorized implementation of the independently consulted next milestone: a small local decision library that accepts2–8caller-supplied English choices and returns an option ID or abstains. Scope is one commerce support-routing workflow, not executing actions or general reasoning. No model training, teacher repair, compression or additional diagnostic chain.

## Artifact and immutable model path

Public API: `Option`, `DecisionProfile`, `Router`, `Decision` from `yus`. Add `yus decide` and an actual interactive local inference example. Existing fixed BANKING77 classifier stays separately available; it is not the runtime-options candidate. Candidate is the ORIGINAL pinned `sentence-transformers/all-MiniLM-L6-v2`, revision1110a243fdf4706b3f48f1d95db1a4f5529b4d41, float32, normalized pooled sentence vectors. Raw request and raw option descriptions, no task prefix, reranking, shortlist, learned head, teacher or preprocessing search. Exact pinned assets are hash-bound before scoring.

Return raw cosine scores, top score, margin, forced-choice ID, selected ID ornull, profile scope and reason. Scores are NOTprobabilities or calibrated confidence. None is a measured top-score abstention rule, not a certificate that no action applies. A profile is required; no silent uncalibrated default threshold.

Input contract:2–8options; unique nonempty string IDs up to128characters; nonempty request/option text up to2048characters; reject duplicate normalized option text. Exact token preflight rejects request>128or option>48tokens, including special tokens. No silent truncation. Ties with top gap<=1e-7abstain; forced-choice ties use canonical option text so order and opaque IDs cannot select a winner. English is the tested scope, not a language-detection guarantee. Invalid inputs throw clear errors, not invented choice IDs.

Cache keys include exact option TEXT, pinned model/revision and raw-text preprocessing version, never ID alone. Bound256text vectors, minimum capacity8; move requested hits before insertion to prevent LRU eviction of needed vectors. Remap vectors to each call's IDs. A lock serializes a router instance; no concurrency speedup claim. `.prepare(options)` explicitly pays/cache-warms option encoding; `.decide` also handles changed options without retraining. No action tools, remote model API or network request per inference after model download.

## Data and independent review

Root authored40development requests before any model outputs:20supported,20none. A separate researcher, without development/implementation/model-output access, authored100acceptance requests:80supported and20none, each2–8options. Ten supported commerce operations: tracking, cancellation, existing-order address changes, intact unwanted returns, already-issued refund progress, arrival damage/fault, wrong/missing contents, payment problems, coupon problems and prepurchase product information. None cases include unrelated shop tasks and valid operations omitted from the supplied options.

These are realistic AI-authored acceptance examples, NOTreal-user logs, human gold, representative population data or natural-user accuracy. Distinct authors/options/wording and canonical exact-duplicate exclusion are checked. Tasks and semantic vocabulary necessarily overlap. This small pack cannot certify broader generalization or a production refusal rate. Human/owner review remains required for such claims; none is fabricated here.

Before any score, one independent verifier saw only a combined shuffled140-case packet and a direct action-coverage contract. Opaque case IDs and rewritten option IDs hide intended gold, development/acceptance roles, factor/source metadata and all model outputs. All140judgments match intended labels,100select/40none,0unclear. Preserve complete packet, mapping, judgments and seal. AI agreement remains provisional. No text or label was revised following model behavior.

## Exactly one baseline, candidate and calibration rule

Lexical baseline: TF-IDF word unigrams+bigrams, default lowercase and L2normalization, accent stripping. Fit only the current request plus its supplied option descriptions, score their cosine similarities. No global acceptance-corpus fit or learned labels. Candidate is original MiniLM cosine only. No Laya/Jev comparison or competitor claim.

Freeze all code/assets/data/reviews/algorithm and this brief in git BEFOREany development scoring. Each backend scores all40development requests once. Its threshold is exactly `nextafter(max(top_score on the20development none cases), +infinity)`. No grid, search, extra rule, per-operation threshold or selected coverage objective. Ties independently abstain. This constructs0/20development-none acceptance by design; it is not an independent refusal result or population guarantee. The lexical calibration record explicitly identifies TF-IDF rather than pretending to be a MiniLM model profile.

Write the candidate profile and both thresholds, development scores and calibration seal. Commit their hashes BEFOREANYacceptance prediction. Acceptance is opened once, with no recalibration, new model, changed prompt or rescue variant afterward.

## Complete acceptance and engineering gates

All100cases are retained, including every error/abstention. On all80supported cases, compute forced-choice correctness even when the policy abstains. Correct-and-accepted coverage is correct selected ID/80, not accuracy on a smaller accepted denominator. On20none cases, count any selected ID as false acceptance. Invalid/missing/error outputs count as failures, never successful refusals.

Conjunctive proposed product budgets:

- At least72/80supported forced choices correct (90%).
- At least68/80supported requests correctly accepted (85%).
- At most1/20none requests accepted. This tiny-count engineering bound does NOTcertify5%population risk.
- At least as many correctly accepted supported requests as the lexical baseline.
- No request errors or failed order/ID/cache/limit fixtures.
- Cached-option warmed p95<=20ms on this AppleM4/MPS; retain all100timings and observed range.
- Both serialized encoder weight bytes and live parameter bytes<=100,000,000.
- Maximum measured process high-water RSS across the main process and3cold children<=1,000,000,000bytes; take their maximum, never their sum. Separate MPS tensor/driver views are reported and must NOTbe added to RSS.

The acceptance pack is a provisional synthetic development milestone, not an untouched broad final benchmark. No improvement claim follows merely from exposing an API. Promotion requires the full screen; failure still delivers a clearly experimental usable artifact and honest limitation report.

## Timing, fixtures, memory and one-attempt stop

Load the candidate in one process, warm once on the first fixed development request, then score each acceptance case once for cached timing. Prepare that case's option vectors and synchronize BEFOREthe timer; timed `.decide` includes request/option validation, tokenization, request encoding, score construction and result. This cached workload does NOTinclude changed-option encoding. A256entry cache need not contain all100case banks simultaneously; each timing explicitly has its current bank prepared.

Separately time20supported development calls with cache cleared before each, including all option encoding. Measure3fresh-process starts on the same first development case: launch-to-exit and model-load+first-decision costs, with cached weights/OSdisk state acknowledged. Report process high-water RSS in bytes using platform-correct resource accounting; it includes imports/runtime/fixtures, not just tensors. Log current MPS tensor and driver allocations separately, not as peak GPUmemory. Shared-host single-run timings are observational, not serving guarantees or independent latency noninferiority.

Exercise reverse option order and renamed IDs on ALL100acceptance cases with warm cache, without adding those repeats to accuracy denominators/timings. On the first10development cases also exercise cold-cache reverse+renamed IDs. Check same ID with changed text against a cleared-cache recomputation (choice/forcedchoice equal, rawscores<=1e-5difference) and actual overlength rejection. Synthetic unit fixtures additionally cover nonfinite scores, ties, duplicate IDs/text, bounded eviction and validation errors. Fixture outputs do not tune thresholds.

Source/token preflight hashes full canonical token IDs for every request and option and blocks truncation. Persistent calibration/evaluation start/outcome/failure guards prevent retries within this attempt. Preserve acceptance scores before later fixtures/measurements can fail. Each scoring stage has a3600second wall budget checked throughout scoring/fixture calls and cold starts; three cold children use the smaller of120seconds and the remaining stage budget. Both saved development thresholds and the candidate profile must reproduce the fixed calibration rule before acceptance opens. One engineering-day scope, no encoder training or additional candidate.

The independent verifier checks contract/separation/calibration/metric/resource arithmetic once. No second teacher study or separate relabeling experiment is part of this milestone. Protected final and all previous separate dataset partitions remain unopened/not accessed by this task; these140authored requests are the entire scoring source. If any quality/resource requirement fails, report it and stop model promotion. No threshold/model menu follows acceptance.
