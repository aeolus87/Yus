# Yus first-product and benchmark contract

Version `yus-tool-routing-v1`, 3 November 2026. Exact quotas, integer gates, budgets and definitions are in [benchmark-contract.json](benchmark-contract.json). This is the M1 specification for later data qualification, not clearance to score or train. Model experiments remain paused.

## First user and workflow

An application developer embeds a small local router before their workflow tools. A user asks for something; Yus receives the request and offered tool descriptions, then returns an offered ID or refuses. The application handles missing arguments, permissions, execution and recovery. Yus does not generate arguments or perform actions.

The first benchmark covers three declared workflow domains: support/commerce, documents/data, and scheduling/productivity. Examples include routing an order-status request, choosing a document converter that returns the required format, and distinguishing listing calendar events from creating one. These describe benchmark coverage, not validated current capabilities or permission to invoke external APIs.

## Input, output and labels

Use English requests and 2–8 supplied tools. Request budget: 128 tokens; each complete tool description: 256 tokens; each text: 2,048 characters. Include tokenizer special tokens. Eligibility uses the pinned baseline tokenizer. Any candidate must consume every frozen complete case under its own tokenizer; overflow fails rather than changing the denominator. The declared baseline normalized-duplicate check also applies, with every collision logged and semantic text bytes preserved. IDs are opaque routing keys. Reject invalid/duplicate input or overflow explicitly; never silently truncate, pad or rewrite descriptions after seeing requests or scores. This versioned research interface does not change the maintained 48-token demo.

Tool text must expose the available facts needed to judge capability, including decisive schema bounds, before requests are authored. Source evidence stays outside semantic features. No gold labels, reviewer reasons, categories or hidden schema facts enter encoder text. Keep input, target and audit metadata physically separate.

Derive the full valid-option set. Any member can be a correct choice. Respect direction, return role, output shape/count, stated preconditions and side effects. Missing identifiers or dates that can be asked for later do not negate an otherwise claimed capability. Preserve the owner's rule: a tool may achieve an explicitly requested independent subgoal; label that as partial-subgoal routing, not full request completion. Ambiguous compositions require adjudication.

Known-none means every offered option is demonstrably incompatible. Missing decisive evidence is uncertain, not an invented negative. The uncertainty cohort requires no provably valid option and at least one undetermined option; expected output is refusal. Mixed known-valid/unknown menus cannot be forced into that cohort or treated as a complete gold set. Preserve and resolve/exclude attempted cases before freeze.

Selection is about described capability, not live account eligibility, connectivity or successful execution. Output policy reasons such as below-cutoff or tie are mechanical explanations; cosine does not prove semantic incapability or identify uncertainty.

## One prospective benchmark

Target **600 core requests plus 60 separate uncertainty requests**, across **30 source components**. Each component contributes 20 core requests: ten supported and ten known-none. Components, exposed operation aliases/versions, copied contracts and authored near-clone/template lineage stay in one partition. Common internal libraries and broad concepts alone are not grouping edges. Disclose provider conventions and broad semantic-template overlap.

- Calibration: 120 core requests, 60 supported/60 none, six components; plus 20 uncertainty requests.
- Development: 240 core, 120/120, twelve components; plus 20 uncertainty requests.
- Confirmation: 240 core, 120/120, twelve new components; plus 20 uncertainty requests, protected from method choice.

Each domain gets one third of core cases and components. The JSON freezes near-balanced 2/4/8-tool quota matrices, including supported/none counts, without requiring impossible equal division inside every domain. Other menu sizes receive interface fixtures but no semantic quality claim from unmeasured sizes.

At least half of supported requests in each domain/partition are ordinary requests. Include at least two atomic multiple-valid cases and exactly two separately labeled independently requested-subgoal cases there. At least 75% of known-none requests in every domain/partition are close semantic mismatches. Uncertainty cases should involve plausible workflow documentation gaps, not a benchmark made solely from artificial microsecond/energy guarantees. Each source component contributes at least one uncertainty case, so source-group resampling has defined uncertainty denominators.

Use native public tool contracts with pinned provenance/licenses; do not invent narrow wrappers to fill quotas. Two fresh answer-blinded reviewers derive all option judgments, with adjudication and exposure logs. AI-only labels remain provisional. Preserve all attempts, exclusions and overflow counts. Group and reserve sources before requests and model scores; confirmation requires a real custodian/access boundary, not just a hash.

M2 proceeds in batches of at most six components. If trustworthy sources or labels cannot meet the design, stop and review a prospective amendment before scoring. Do not quietly shrink denominators, reuse old held-out data or pad examples. The previous controlled seed remains construction/regression evidence, not this benchmark. There is no pretraining-novelty claim.

## Comparator, policy and quality gates

The sole initial comparator is unchanged `all-MiniLM-L6-v2`, revision `1110a243fdf4706b3f48f1d95db1a4f5529b4d41`, using independent raw-text normalized embeddings/cosine and native 256-token wrapper. No banking head, instruction, teacher or hidden facts. Per frozen model, set one cutoff to the next representable value above its highest calibration known-none top score; exact ties refuse. No threshold grid, old-profile reuse or uncertainty-based tuning.

On development and again on confirmation, all these engineering gates apply:

- Useful correct acceptance: **at least 108/120 supported**.
- Wrong supported answers accepted: **at most 2/120**.
- Unsupported answers accepted: **at most 6/120**.
- Each domain: at least **32/40** useful supported answers and at most **4/40** unsupported accepted.
- Uncertainty cohort: at least **18/20 refused**. No runtime errors on any qualified core or uncertainty input. Errors/timeouts are not refusals and cannot satisfy the uncertainty gate.

A quality-changing candidate additionally needs at least **six more useful correct answers out of 120**, with no increase in wrong-supported or known-none accepted counts and no reduction in uncertainty refusals, on the same paired cases. It must pass development before confirmation. If the unchanged baseline already satisfies the product contract, it can win; we do not require training for ownership's sake. Cost-only work needs its own frozen quality-preservation comparison.

Report all numerators/denominators, supported refusals, forced-choice accuracy, ties/errors and domain/menu/component/phenomenon strata. Also separate atomic full-output routing from independent-subgoal routing; useful selection is not full multi-goal completion. Accepted-only accuracy and one blended overall score do not decide the winner. Freeze 10,000 paired, domain-stratified source-component bootstrap resamples with seed 87; 95% percentile intervals are report-only, not a post-result gate switch. These are empirical engineering targets, not population guarantees. Twelve development clusters and a balanced stress mix do not establish real-traffic prevalence or high-confidence safety.

## Resource gates and experiment limits

The aggregate of serving model weights, required learned heads/scoring-policy weights and calibrated profiles must fit within 100 MB. Retain 1 GB whole serving-process peak RSS, 20 ms warm full-handler p95 and 100 ms model-ready first-handler p95 on the declared Apple M4/MPS/FP32 setup. Include validation, tokenization, scoring, policy and serialization with device synchronization. Report launch-to-first including imports and model/tokenizer load separately; after-load timing is not startup latency. No hidden warmup, result cache or HTTP latency claim. Empty-cache, changed-menu and pressure/revisit handler p95 must also remain at most 100 ms.

Freeze exact OS/dependencies, one CPU/inter-op thread, production cache capacity 256, ten fresh-process trials per arm/menu size and 100 warm trials per condition before running. Include changed text with reused IDs and all-changed menus. Eviction qualification requires more than 256 distinct, source-qualified native tool descriptions; if unavailable, that claim stays unqualified. The earlier capacity-eight diagnostic cannot satisfy it. Record tokenizer/profile/dependency/cache bytes separately and never add overlapping device/RSS accounting.

One baseline model-phase run after data/harness clearance, capped at two local wall-hours. One justified learning recipe later, capped at one fit, 1,280 steps, one training wall-hour and two experiment wall-hours; freeze the actual lower recipe before execution. These caps do not choose a loss or authorize optimization. No automatic retry, sweep, checkpoint selection, paid/distributed compute or protected-data rescue. One confirmation consumption for the frozen selected pair; failure closes it without retuning.
