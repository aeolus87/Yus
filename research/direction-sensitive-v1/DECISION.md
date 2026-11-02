# Direction and return requirements: research decision

2 November 2026. Research only. No model forwards, training, cutoff changes or held-out access.

The failed 256-token trial establishes a discrimination problem, not just an input-length problem. Three supported development requests rank the wrong operation first before refusal. An unsupported decode request receives cosine 0.75895, above every supported calibration maximum (0.66480). Lowering a cutoff cannot reverse the wrong rankings and cannot preserve all those supported calibration cases while excluding that inverse-operation case.

## What the mistakes mean

- **Direction:** encoding turns plain text into escaped text; decoding does the reverse. Topic vocabulary overlaps, but the requested transformation is opposite. This is not necessarily grammatical negation.
- **Return role:** an element and its position are different answers even if both happen to be integers. Checking only primitive data types is insufficient.
- **Return shape:** one element and an array containing one element are different contracts. An element may itself be an array, so role and container must remain distinct.
- **Cardinality:** returning three sampled elements differs from returning every element shuffled. A shuffle is not a direct substitute without an additional operation the tool does not promise.

The current scorer independently encodes each complete text into a normalized vector and compares cosine similarity. Similarity is not a capability guarantee. Mean pooling is part of this pipeline, but these observations do not isolate pooling, training objective or document-length effects as the cause. Eight supported development requests from one ecosystem are a diagnostic sample, not a general accuracy estimate.

## Evidence informing the choice

[NevIR](https://aclanthology.org/2024.eacl-long.139/) demonstrates negation failures and finds joint pair encoders strongest among its tested architecture groups. Its task is not tool support, and it does not establish our candidate's accuracy.

[Augmented SBERT](https://aclanthology.org/2021.naacl-main.28/) supports transferring a qualified joint scorer into an independently encoded student. This is a later option, not justification for trusting an unqualified teacher.

A [2026 compositional-retrieval preprint](https://arxiv.org/abs/2604.16351) reports retrieval regressions from targeted negative training and limitations of MaxSim on structural near-misses. This cautions against immediately fine-tuning the current encoder or assuming token matching alone solves direction. Its synthetic near-miss results and theory are not proof of an unavoidable Yus ceiling.

## One next prerequisite

Qualify **one tiny joint request/tool scorer** on a newly frozen diagnostic protocol. Prefer assessing it as a possible standalone replacement, rather than adding it beside the existing encoder. It reads the request and tool together, so token interactions can depend on both texts. This is an architectural opportunity, not demonstrated reasoning ability.

The candidate is `cross-encoder/ms-marco-TinyBERT-L2-v2`, revision `81d1926f67cb8eee2c2be17ca9f793c7c3bd20cc`. Pinned metadata records two layers, width 128, 4,386,049 FP32 parameters and 17,544,196 parameter bytes, versus the existing 22,713,216 parameters. This excludes file overhead, tokenizer, installed packages, activations and resident memory. Its single raw relevance logit is neither a three-class support/contradiction/unknown output nor an entailment probability. The source-label rubric can retain those three states, but the score-to-decision mapping must be frozen separately. Its MS MARCO relevance training may still confuse support with relatedness. No checkpoint was downloaded or run for this research.

Unlike cached bi-encoding, joint scoring repeats tool processing per request and scales with the number and length of options. Smaller weights alone do not establish faster first use or menu latency. The current 107–139 ms model-ready first request and 2.10–2.36 s launch-to-first remain failed historical measurements.

Do not train a student yet. If the joint scorer demonstrates useful capability discrimination but fails serving cost, a separately reviewed teacher/distillation study becomes a conditional alternative. Failure of the joint scorer must not trigger an automatic model search on the same reservation.

## Required before another model call

1. Freeze one checkpoint, complete pair template, raw score semantics, token/character accounting, overflow behavior and resource budget. Pair limits include both texts and special tokens; no silent truncation of important facts.
2. Independently author and review fresh source-grounded menus and requests across multiple ecosystems. Split by source and operation family before model scores. Include direction, return role, container, cardinality, negation scope, unrelated requests, optional arguments and multiple-valid tools. Retain unknowns separately from known unsupported requests. Existing failures are development witnesses only; the original 24 held-out requests remain sealed.
3. Freeze calibration and quality gates before scores. Report forced complete-set accuracy, useful correct acceptance, wrong acceptance, supported refusal and unsupported acceptance separately, overall and by family/category. Include ordinary controls so a four-error patch cannot qualify. No training or per-case keyword vetoes in this first candidate qualification.
4. Compare to a frozen baseline under matched sources, full menus, input information and selection policy. Calibrate each score scale only on its designated calibration set using a prospectively fixed rule; never reuse a cosine cutoff for a joint model. This is not a cutoff-lowering experiment.
5. Measure full first-use path, model-ready first forward, warmed empty-menu cache, repeated requests, changed menus, cache pressure/eviction/revisit, process RSS and artifact bytes at 2/4/8 options. Include tokenization, pair construction, scoring, any extraction and serialization in whole-handler measurements. Preserve existing targets: total deployed weights <=100 MB, peak process RSS <=1 GB, cached whole-handler p95 <=20 ms and model-ready first/uncached request p95 <=100 ms; report launch-to-first separately. Separate startup from steady state and synchronization from asynchronous dispatch. Freeze numeric gates, repeats and stop rules in the execution plan; these research notes alone do not clear execution.

Structured capability facts remain useful audit material. A symbolic compatibility checker is not selected as an end-to-end solution because extracting correct request requirements is unresolved and hand-labeled request fields would hide that cost. A learned token interaction verifier is also deferred: it adds training, token cache and per-option complexity before we know whether joint-text scoring supplies useful signal.

No improved accuracy, refusal rate or speed is claimed. The next milestone is a verifier-cleared, falsifiable candidate qualification plan, not deployment.
