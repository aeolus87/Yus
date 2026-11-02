# Long tools: use the existing context before adding another model

**The next candidate is complete, reviewed prose up to the pinned encoder's existing 256-token input limit.** The current 48-token action limit is our application policy. This study changes no runtime policy; it checks the consequences using already sealed text and token counts.

Researcher and independent verifier were consulted before execution. The verifier sealed independent criteria, reviewed the proposal, then approved the exact saved-count script and input manifest. The audit did not load a tokenizer or model, inspect queries or answers, rewrite facts, change thresholds, or retest the old model cohort. A separate direct replay verified every result.

## What the unchanged definitions can fit

- 48-token option budget: 33 of 58 reviewed definitions qualify, covering 40 matched occurrences and 6 of 36 complete menus.
- 128-token option budget: 42 definitions, 53 matched occurrences and 9 complete menus.
- 256-token option budget: 51 definitions, 70 matched occurrences and 21 complete menus.

Every scenario retains the same 2048-character limit. All 58 texts satisfy it. All 110 original options remain counted, including 29 unmatched native definitions. The 128 scenario changes only the hypothetical option budget; it does not change the request limit.

At 256, forest (48 tokens), weather (138) and EcoIndex (109) all fit without deleting a fact. Five other definitions still overflow: headlines (379), flight one-way search (367), round-trip booking (424), round-trip search (424) and one-way booking (361). Contract049's accounting failure and contract058's stock-mutation ambiguity remain excluded unchanged.

The 15 ineligible menus have distinct causes in this particular inventory: 10 contain unmatched native options, three contain token overflows, one contains the accounting failure and one contains the source ambiguity. Larger context cannot repair missing documentation or ambiguous meaning. Reason categories can overlap in general; the audit preserves all reasons rather than assuming disjointness.

This is **input availability**, not accuracy. The 48-token interface rejects a long menu as unsupported input; that is neither a wrong prediction nor a correct task refusal. The 256-token scenario has not demonstrated that the encoder understands every retained detail.

## Why this is the first candidate

The pinned SentenceTransformer configuration is 256 tokens. Its BERT architecture has 512 positional entries, but switching the wrapper to 512 would be a separate intervention. The author reports fine-tuning with a 128-token sequence length; neither architecture capacity nor text preservation proves long-input matching quality. We do not activate 512 or claim arbitrary-length support.

Keeping the same encoder adds no model parameters. The router already stores one 384-number vector per cached action, so longer action text does not increase that vector's dimensions or the number of query-to-action dot products. Caching is existing behavior, not a new invention here. The current implementation still tokenizes options on cache hits, and full text, Python objects and allocator overhead consume memory beyond vector payload.

Longer text can make first preparation, changed menus, batch padding and activations more expensive. A menu used once does not get a free preparation step. Cached, first-menu, changed-menu, eviction and cold-process costs must all be measured before calling the candidate fast. No latency, resident-memory, accuracy or refusal result was measured in this study.

## Why defer the more complicated methods

ColBERT-style late interaction can cache finer-grained representations, but needs a trained retrieval design and more vectors/storage. PLAID targets large passage indexes; its reported speedups do not establish an advantage for our two-to-eight options. Splitting a tool and taking its best-matching chunk can confuse one supported feature with satisfying an entire request, and can reward tools with more chunks. A typed capability checker still needs to interpret the user's request; an extra model or parser adds cost and its own failure modes. Shortlisting can discard the correct action before the final reader sees it.

These remain possible later experiments. First establish how the simpler faithful whole-text baseline behaves. More machinery is warranted only by a documented coverage or measured quality/cost failure under a preregistered requirement.

## Next milestone, before any model forward

Qualify a bounded fresh-source study, with representations frozen before query authoring, independently checked complete action sets, distinct source-family reservations, and explicit unknown/overflow behavior. Include long-only menus, short compatibility controls, unsupported requests, conjunctions, negation, output-versus-input distinctions and important facts at different positions. These are collection requirements, not new benchmark results.

The future `whole-prose-256-v1` identity must bind model revision, representation bytes, request128/action256/character2048 limits and profile compatibility. No old refusal cutoff is inherited. Preserve 48 as an input-availability comparator; paired short controls should be unchanged, while 256-only menus need absolute quality evaluation rather than a claimed matched 48 accuracy improvement. Freeze calibration, quantitative quality/resource targets and the exact harness with independent review before any inference. The present research does not approve a model run or runtime activation.

## Evidence

`researcher-proposal.json` contains primary-source findings and alternative methods. `independent-criteria.json`, `protocol-review.json` and `execution-review.json` precede the audit. `input-manifest.json` binds exact inputs. `saved-count-audit.json` preserves every contract and complete-menu reason at each budget. `audit-verification.json` independently reproduces the results. `pinned-configs.json` contains metadata only.

Primary sources: [MiniLM model card](https://huggingface.co/sentence-transformers/all-MiniLM-L6-v2), [pinned 256-token wrapper configuration](https://huggingface.co/sentence-transformers/all-MiniLM-L6-v2/raw/1110a243fdf4706b3f48f1d95db1a4f5529b4d41/sentence_bert_config.json), [ColBERT](https://arxiv.org/abs/2004.12832), [ColBERTv2](https://arxiv.org/abs/2112.01488), and [PLAID](https://arxiv.org/abs/2205.09707). Their mechanisms and configuration inform the design; our saved-count audit supports only the local availability numbers.
