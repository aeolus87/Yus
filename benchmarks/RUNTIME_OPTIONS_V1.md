# Runtime options v1: usable interface, failed quality acceptance

Yus now exposes a real local `Router.decide(request, options)` API, CLI and interactive demo. It accepts2–8caller-supplied choices and returns a supplied ID or abstains, without retraining when choices change. It uses the ORIGINAL22,713,216parameter MiniLM sentence encoder, not the offline repaired teacher or fixed banking head. No support action is executed.

**The complete acceptance screen fails.** MiniLM ranks69/80supported requests correctly (86.25%, target90%), and correctly accepts13/80(16.25%, target85%). It abstains on67supported requests. It accepts0/20unsupported requests and makes0wrong accepted supported decisions, but the low coverage prevents a release claim. These are provisional AI-authored examples, not real-user or general-purpose accuracy. No post-result threshold adjustment occurred.

## Fixed baseline, candidate and stages

Freeze commit **93404a5** binds implementation, pinned encoder/tokenizer/pooling assets,40development and100acceptance requests, independent blind review, calibration rule, measurements and this study's [prospective brief](RUNTIME_OPTIONS_V1_BRIEF.md). Exactly one lexical baseline and one existing neural candidate. No training, teacher use, compressed checkpoint, reranking, new prompt, score menu or candidate selection.

MiniLM encodes raw request and option descriptions separately, normalizes vectors and uses cosine dot products. Lexical TF-IDF uses word unigrams/bigrams and fits only the current request/options, not the acceptance corpus or labels. IDs are opaque; neither model is trained on these labels. Ties abstain, with ID/order-independent text ordering for the diagnostic forced choice. The returned scores are not softmax probabilities or calibrated confidence.

The refusal rule was fixed before scores: for EACHbackend, threshold is the next representable float above the maximum top score among20development none cases. Thresholds are **.25688295082580187lexical** and **.5703320799000267MiniLM**. The candidate profile, complete development evidence and both thresholds were committed as **fb8c50f** BEFOREacceptance predictions. Evaluation independently replays saved development score arithmetic, thresholds and profile/source identity before opening acceptance. Development-none rejection is constructed by this rule, not an independent risk estimate.

## Acceptance data and review

The implementation author wrote40development cases (20supported/20none), before any score and without reading acceptance text. A separate author wrote100acceptance cases (80supported/20none), without development, implementation-feedback or model-output access. Supported requests cover10commerce support operations,8each; supplied sets contain2–8choices with varying descriptions/subsets/opaque IDs. None cases include tasks outside the offered taxonomy and relevant shop actions omitted from the particular option set.

These are realistically phrased AI-authored cases, not natural-user logs or human gold. Shared task vocabulary and semantic operations limit independence. Canonical request duplicates across partitions are excluded. Before model scoring, an independent verifier saw only a combined shuffled140-case packet with rewritten option IDs and action-coverage contract, no gold/partition roles/model outputs. All140judgments agree with intended labels:100select,40none,0unclear. No labels/texts were changed after a model result. [Complete review/seal](runtime-options-v1-review-protocol.json). Human/owner review remains necessary before production claims.

## Full quality outcome

- Lexical baseline:34/80forced choices correct (42.5%);0/80correctly accepted;80supported abstentions;0wrong accepted;0/20none accepted;0errors.
- MiniLM:69/80forced choices correct (86.25%);13/80correctly accepted (16.25%);67supported abstentions;0wrong accepted;0/20none accepted;0errors.

Forced-choice accuracy includes all80supported requests even when the score policy abstains. Correct-and-accepted coverage also divides by80, not by a smaller accepted subset. Request errors are failures, not successful refusals. All100outputs are preserved.

MiniLM fails the72/80forced-choice and68/80correct-accepted targets. It passes the<=1/20none-acceptance check and no-worse-useful-count-than-lexical comparison, but a lexical policy that refuses every supported request is a weak operational comparator. Better lexical-relative counts do not rescue the absolute failures.0/20unsupported acceptance does not certify a5%population bound or reliable refusal on arbitrary candidate banks.

This identifies a practical gap in the actual runtime interface: conservative refusal discards many supported requests, and even the unrestricted ranking misses11supported cases. It is not just a slow implementation problem, and lowering the threshold would not fix those11rankings. No calibration rescue or additional model attempt followed acceptance.

## API behavior and engineering checks

The API rejects invalid IDs/duplicate normalized descriptions and overlength input without silent truncation. Limits are128request tokens and48option tokens, including special tokens; dataset maxima are31and20respectively. Exact text/model/revision/preprocessing cache keys prevent reused IDs from retaining stale vectors. The cache is bounded at256option texts and requested hits are protected during eviction. A router instance serializes calls; no concurrency performance claim is made.

All100acceptance cases pass warmed reverse-order and renamed-ID checks. The first10development cases also pass cold-cache reverse+rename checks. A real changed-description/same-ID decision matches a cleared-cache recomputation within1e-5raw-score tolerance and with identical selected/forced IDs. Actual overlength rejection passes. Unit tests cover ties, nonfinite scores, invalid/duplicate inputs, remapping, eviction and refusal-aware metric/calibration arithmetic. All declared runtime fixtures pass; there are no request errors.

The prototype includes [public API code](../src/yus/runtime.py), `yus decide`, an [interactive actual-inference demo](../examples/runtime_options_demo.py), [example choices](../examples/commerce-options.json) and [usage/limits](../docs/runtime-options.md). This is a working engineering artifact despite the failed quality screen. It is explicitly experimental; the fixed banking specialist remains separately available.

## Latency, startup, size and memory

AppleM4, float32MPS, same pinned encoder.100acceptance decisions with the CURRENTcase's options explicitly prepared before timing: median**5.1005ms**,p95**5.6928ms**,max8.3831ms. The timer includes validation/tokenization/request encoding/scoring/result construction, but excludes option encoding already paid by `.prepare`, model loading and network download. The256-entry cache need not hold every acceptance bank at once; each timed call's bank is prepared immediately beforehand. All100timings are retained; no slow results removed.

Twenty supported development calls with cache cleared before each include changed-option encoding: median**11.7743ms**,p95**24.6859ms**. Those measurements are separate from the cached<=20msgate and have no declared uncached pass bound. Do not advertise5.69msfor arbitrary first-time options.

The20changed-option raw timing samples were not retained; these aggregates cannot be independently recomputed. No timing rerun was used to replace them. All100cached timing samples remain attached to individual outputs and their percentile was independently recomputed.

Three fresh-process launch-to-exit times are3.4750,2.5535,2.6609seconds; model-load+first-decision portions2.8194,2.0234,2.1119seconds. Weights and OSdisk caches were already present; this is not an uncached download or machine-reboot test. The same first development request is used; its policy abstains, which is still a valid completed inference.

Parameters:**22,713,216**; live float32parameter bytes:**90,852,864**; serialized weight file:**90,868,376bytes**. Both size checks satisfy100,000,000bytes. No compression or new trained model is claimed.

Main-process high-water RSS:**660,307,968bytes**. The3cold children peak at468,926,464;615,366,656;531,464,192bytes. The gate uses their maximum, not sum, so the measured process<=1,000,000,000byte budget passes. MPS separately reports91,165,184current tensor bytes and1,099,644,928driver-allocated bytes after fixtures. These are different, potentially overlapping accounting views, not peak GPUmemory and must not be added to RSS. Dependencies/runtime/activations/caches are not represented by parameter bytes alone.

All speed/memory numbers are one local shared-host observation, not production serving guarantees. Scoring/fixtures/cold starts complete in13.4589seconds of evaluation-stage wall time, excluding prefatory integrity checks and later independent audit/reporting. No3600-second budget exhaustion or runtime failure occurred.

## Independent result check and actual demo

All**92software tests pass**. The independent verifier replayed the public Router on all100acceptance cases once: raw scores match exactly (maximum difference0), as do selected/forced IDs and refusal reasons. Saved development thresholds, profile, case coverage, quality counts, gates, cached p95 and maximum measured process RSS arithmetic all match. The verifier reviewed the fixture implementation and empty failure record but did not exhaustively repeat every fixture. This is same-host correctness verification, not human validation or independent model training. [Review record](runtime-options-v1-independent-review.json).

The one-shot CLI and interactive demo also run actual local inference with the committed profile. On the declared lamp-arrived-broken example, the best-ranked action is `damage`, but top score.5104856falls below.5703321and the policy abstains. That result is retained as an honest smoke test of the interface and its current limitation, not replaced by a more flattering example. The example executes no action.

## Decision

Ship the API/demo as an **experimental prototype**, retain the profile and all failures, and stop the model attempt. Passes: none-count criterion, lexical useful-count comparison, no request errors, real invariance/limit fixtures, cached p95, model bytes and measured process RSS. Fails: forced-choice correctness and useful supported coverage. No production-ready/general-decision-library, safe-abstention or competitor-superiority claim follows.

This task scores only the140new authored cases and declared mechanical fixtures. No prior protected-final dataset, separate source calibration/development/OOD partition or teacher diagnostic is opened. Independent verification checks the implementation/records without fitting another threshold. The next quality work should address the observed runtime routing errors and refusal/coverage tradeoff in this interface; no extra study, loss, threshold menu or training is executed here.

[Saved summary](results/runtime-options-v1-summary.json), [all acceptance outputs](results/runtime-options-v1-scores.json), [calibration seal](models/runtime-options-v1-calibration-seal.json), [experimental profile](models/runtime-options-v1-profile.json), [independent review](runtime-options-v1-independent-review.json).
