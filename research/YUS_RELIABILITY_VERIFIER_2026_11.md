# Yus reliability verifier

1 November 2026. Research only. Read TINY_NLI_V1_RESULTS and YUS_REBOOT_DECISION, not fresh300. No model download, inference or training. Public source inspection only.

## Provisional verdict

Task-matched action-applicability supervision with explicit unsupported examples is the strongest next direction. Neither a set-aware NONE head nor cached interaction is established as the most reliable architecture. First establish trustworthy labels. The failed tiny NLI experiment rejects that checkpoint/template, not all entailment models. A learned NONE class can memorize candidate count, author style and operation taxonomy. Pairwise applicability can miss ambiguity and multi-action requirements. Neither architecture fixes ambiguous runtime descriptions.

## Primary evidence and counterexamples

1. [SGD format and license](https://raw.githubusercontent.com/google-research-datasets/dstc8-schema-guided-dialogue/master/README.md): active_intent means intent currently being fulfilled, not current utterance's requested executable operation. Native NONE means no active intent, not absent offered action. User acts distinguish INFORM_INTENT, AFFIRM_INTENT, NEGATE_INTENT and slot-only INFORM. SGD/SGD-X are CC BY-SA 4.0; adapted corpus redistribution must retain attribution, license and modification notices. Do not silently call this permissive Apache/MIT training data or resolve downstream-weight licensing by assertion.

2. [Public SGD sample](https://raw.githubusercontent.com/google-research-datasets/dstc8-schema-guided-dialogue/master/train/dialogues_001.json): dialogue 1_00000 introduces restaurant search, then a San Jose slot-only reply retains FindRestaurants. Flattening state into utterance-only action labels teaches recovery of unavailable history. Slot-provision is not a new standalone restaurant-search request.

3. [SGD original paper](https://arxiv.org/html/1909.05855v1): simulator framework plus human dialogue paraphrasing. Human wording is useful, but this is not unprompted production traffic or independent human operational labeling.

4. [SGD-X paper](https://arxiv.org/html/2110.06800): five schema variants from 400+ crowd authors. SGP-DST JGA60.5 to49.9; T5DST72.6 to64.0. These are state-tracking results, not router scores. Vetting accepted descriptions/names with meaning supplied by service context, e.g. SearchByLocation replacing home search. Preserve service context when constructing capability text. Variants share dialogues/operations and must remain in one split group; they are wording robustness views, not independent semantic families.

5. [ToolBench/ToolLLM](https://arxiv.org/abs/2307.16789): 16,464 RapidAPI APIs across49 categories; ChatGPT generates instructions and searches solution paths. Known-tool-conditioned requests favor supported cases. Trace omission is not proof another tool is inapplicable. Useful training lead, not exhaustive negative labels or human gold.

6. [ToolACE](https://arxiv.org/html/2409.00920v1): 26,507-API pool, synthetic user/assistant/tool agents, rule and LLM verification. Includes irrelevant-tool and missing-parameter cases, which require distinct conversion labels. One illustrated unavailable-tool answer conflates absent functionality with missing parameters. [Author release](https://huggingface.co/datasets/Team-ACE/ToolACE) exposes11.3k train rows, Apache-2.0 metadata, not26,507 executable APIs. LLM verification consensus is not independent human truth.

7. [BFCL V2 Live author description](https://gorilla.cs.berkeley.edu/blogs/12_bfcl_v2_live.html): user-submitted queries/documentation with filtering and irrelevance categories. Strongest natural-query lead here. Human query origin does not establish every derived label as human gold; irrelevant/low-quality requests may not express a coherent omitted action. Once inspected, public benchmarks are development evidence, not permanently clean finals.

8. [When2Call paper](https://arxiv.org/html/2504.18851v1): BFCL Live-derived test, APIGen-derived training, synthetic new questions/options. Test contains0 direct-answer correct,1295call,1062followup,1295cannot-answer. Ignoring direct answer exploits construction. Manual generation audits report94% answer quality,82% question quality, not full human adjudication. Missing required arguments means follow-up, not absent action. [Repository](https://github.com/NVIDIA/When2Call) retains source_id/orig_tools for grouping; these must not become model input. Apache license plus third-party notices require checking.

9. [ToolRet paper](https://arxiv.org/html/2503.01763v1): roughly7.6k queries,43k tools,200k+ training instances. Table4 gives MiniLM NDCG@10=16.30. Avoid copying abstract's best33.83 claim: same table has bge-reranker-v2-gemma35.51. Retrieval does not establish NONE acceptance risk over2–8 candidates. Target-aware generated instructions alter available information. ToolBench/ToolACE/APIGen source overlap means dataset-name-only splitting leaks lineage.

10. [Conformal Risk Control](https://proceedings.iclr.cc/paper_files/paper/2024/hash/f3549ef9b5ff520a7e41ff3cc306ab2b-Abstract-Conference.html): original expected bounded monotone-loss guarantee assumes exchangeable calibration/test observations. It does not manufacture ranking signal or certify arbitrary description shifts. Accepted-error fraction is a ratio, not automatically a monotone loss. Specify exact loss/theorem, separate model selection, calibration and final evaluation, and distinguish marginal error, unsupported acceptance and conditional accepted error.

11. [Proving Test Set Contamination](https://arxiv.org/abs/2310.17623): canonical-order likelihood versus shuffled examples enables contamination testing under assumptions. Failure to detect is not proof of absence. Public corpus paraphrases and exact-string deduplication do not establish independent semantic evaluation; preserve source/API lineage and generator provenance.

12. [Limits of distribution-free conditional predictive inference](https://www.stat.berkeley.edu/~ryantibs/papers/limits.pdf): exact conditional guarantees require assumptions for informative inference. This is a regression theorem, not a router-specific impossibility theorem. Direct identifiability counterexample: identical request/option prose can correspond to different hidden API capabilities or permissions. A text-only deterministic router answers identically while the correct answer differs. Unrestricted arbitrary-description reliability therefore cannot be promised. Require sufficient capability descriptions and permit ambiguity abstention.

## Minimum falsifiable next step

Prepare40 public source episodes as development-only label-feasibility evidence:20 explicit current-turn intent introductions from SGD with service context,20 coherent BFCL/When2Call-origin cases spanning action-present, omitted-action and missing arguments. Counts are proposed feasibility sizes, not power calculations. Keep fresh300 untouched.

Retain source context/state/actions separately from runtime-visible inputs. Construct gold-present and gold-removed twins with equal candidate counts, replacing removed gold with reviewed near competitors. Label applicability, missing arguments, absent capability, insufficient context and multiple-valid-actions before mapping into the public API. Keep twins and all schema variants together in every split.

Have two humans annotate independently, blind to native state and generated answer labels, then adjudicate. Quarantine textually underdetermined cases rather than force NONE. Predeclare feasibility failure if over10% of attempted records require hidden context or fewer than90% of eligible labels agree before adjudication. These are proposed engineering gates, not statistical reliability guarantees.

Only after success qualify a larger corpus and one training experiment. Separate semantic/API families and source descendants across train/development/calibration/final. Report source and failure-type strata. Add paired ID/order, paraphrase, count, distractor-replacement and minimal action-changing-word tests. These detect shortcuts without proving their absence. Compare proposed set-aware architecture with matched pairwise applicability supervision, same budget and splits; do not let architecture/data/negative policy all change invisibly.

## Recent calibration counterevidence requested by root

[Shift-Jev, October2026 preprint](https://arxiv.org/html/2610.34329v1) splits calibration into risk-fitting/threshold-proposal and independent certification halves. Its within-regime guarantee requires exchangeability; unseen-shift violation counts are empirical. At5% target, ID-only certification failed in five of six Qwen runs, abstaining on everything. Correct-option-removed abstention ranged14–72% for Qwen3-4B seeds. The abstract reports3–5/27 violations at10% target for learned scores; discussion reports best rules2–3/27, so bind each number to its exact comparison. Model sizes0.6B/4B are outside Yus caps. This is counterevidence to universal certification, not a ranking fix or evidence about proprietary Jev training. Code was promised for camera-ready, limiting immediate reproducibility.

[Typed Decision Models under Prevalence Shift](https://arxiv.org/abs/2610.26325), another October2026 preprint, compares three TDMs/backbones/classifiers on five public datasets with35 predeclared paired tests. Training gains are not uniform: Nimble-9B loses12 Macro-F1 points on financial sentiment versus its backbone. Jev is neither uniquely fragile nor uniformly superior; calibration weaknesses already exist without shift. This supports task-specific matched evaluation, not an assumption that typed outputs or decision training alone ensure reliability.

Even zero errors in20 genuinely iid Bernoulli trials has one-sided95% upper bound about13.91%; current AI-authored cases do not justify those population assumptions. Do not present this arithmetic as a real-world Yus guarantee.
