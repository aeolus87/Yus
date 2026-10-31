# Pre-audit research verification: what is justified next

Date: 2026-11-01. Status: **research and verification completed; the proposed neighborhood/label audit has not run**. No encoder forward, new model scores, threshold selection, classifier fitting or reserved-data access in this pass. The only new numerical check is fitting-only tokenizer/mean-denominator metadata.

## Decision

The proposed next audit is justified as a way to distinguish measurement failures and clarify the next hypothesis. It is not a verified improvement method. Both independent roles support a bounded measurement audit and reject a guaranteed-success claim. Preserve the original MiniLM block6 head, references and pooling during it. Do not add a new pooling setting, ratio gate, subspace or training objective to obtain a favorable result.

## New concrete clue: instruction positions enter our average

Code inspection confirms `adequacy.Cache` prepends a fixed instruction, while `adequacy.raw_forward` and `layer_support.pool_hidden` average all attended positions, including that instruction and special tokens. This is intentional in the frozen experiments, not an implementation mismatch discovered after the result.

Using only the1,539fitting requests and the pinned local tokenizer, every input has11instruction tokens and2special tokens. Median full input length is21tokens. The median equal-token arithmetic share is therefore **11/21=52.38% instruction**, and **13/21=61.90% instruction plus special positions**. Full min/q25/median/q75/max lengths are14/19/21/23/42. [Reproducer](../scripts/check_pooling_input_metadata.py), [source-bound metadata](pooling-input-metadata-v1.json).

These are shares of the pooling denominator, **not shares of a decision, semantic content, vector norm or causal influence**. Contextual instruction states can contain information about the request, and request states can contain instruction information. A shared prefix could create a common component, particularly early in the encoder, but this has not been established for our hidden states. High cosine scale by itself does not explain failure because each gate has its own calibrated threshold. Ranking/tradeoff effects would need a separate controlled experiment.

[Official Sentence Transformers pooling documentation](https://www.sbert.net/docs/package_reference/sentence_transformer/modules.html) explicitly supports including or excluding prompt positions. [Its prompt-training guide](https://sbert.net/examples/sentence_transformer/training/prompts/README.html) describes model-dependent practice, including INSTRUCTOR/NV-Embed exclusion and the author's experience that inclusion can work better. This is evidence that the choice merits scrutiny, not a universal recommendation to exclude prompts. MiniLM is not INSTRUCTOR; changing pooling after task fine-tuning can introduce a training/serving mismatch. Simply setting a library flag would also not change our custom `raw_forward` averaging code.

Both independent roles were asked to challenge this clue. It remains an **untested measurement confound**, not a cause or a fix. Keep pooling unchanged during the next cached-feature audit. Any later ablation must have its own frozen protocol and prospective evidence.

## What the stronger methodological sources verify

### One cutoff cannot identify separability

[OpenOOD, NeurIPS2022](https://arxiv.org/abs/2210.07242) distinguishes an operating-point false-positive rate from AUROC, a ranking summary across thresholds. [Selective-classification evaluation analysis,2024](https://arxiv.org/html/2407.01032v2) likewise separates fixed operating points from broader method evaluation and shows that aggregate metric choice matters. Neither source validates our task or supplies a deployment guarantee.

Our90%macro unknown acceptance establishes failure of the specified calibrated gate on these development intents. It does not establish absence of score ranking signal, much less absence of information in the384-dimensional representation. The next audit should show both the fixed calibration-derived operating points and the empirical existing-score frontier. Any threshold chosen from development outcomes is an oracle diagnostic, not a deployable or confirmed cutoff. A strictly increasing score transform preserves ordering; it cannot repair ranking by itself.

### Local class agreement is not membership

[Trust Score, NeurIPS2018](https://proceedings.neurips.cc/paper_files/paper/2018/file/7180cffd6a8e829dacfc2a31b3f72ece-Paper.pdf) includes density filtering and a ratio of competing-class to predicted-class distance. Its theoretical target is agreement with the Bayes-optimal classifier under assumptions, not a guarantee of identifying every error. Its high-dimensional experiments include weak/negative findings. A high unfiltered ratio can occur for an unsupported input, even when every absolute distance is large. Our proposed measurements are an adaptation, not a reproduction or an OOD guarantee.

[DNNC, EMNLP2020](https://aclanthology.org/2020.emnlp-main.411/) is direct intent/OOS evidence for **trained** pairwise query/example comparison. It does not establish that fixed MiniLM neighborhoods or label-name cosine suffice. [KNN-Contrastive Learning, ACL2022](https://aclanthology.org/2022.acl-long.352/) also changes representation training. Its findings motivate neighborhood inspection, not a posthoc ratio promotion.

### Action support and label validity need separate checks

[MTOP](https://arxiv.org/abs/2008.09335) is hierarchical semantic-parsing data. Our top-level classification task is an adaptation; annotation labels do not automatically define a deployed capability contract. Familiar vocabulary can legitimately express an unsupported action. Conversely, missing context or ambiguous wording can make an annotated root difficult to justify from text alone.

[Hard-negative OOS research,2024](https://aclanthology.org/2024.lrec-main.674/) establishes that similar-looking unsupported examples challenge tested intent classifiers. It does not identify the cause of Yus failures. [ASoul,2022](https://aclanthology.org/2022.emnlp-main.18/) documents noisy hard pseudo-OOD labels when generated samples overlap supported intents. This supports reviewing definitions before generating negatives or fitting an unknown class.

## Verified constraints for the next audit

1. **Source integrity first.** Original MiniLM block6 and its unchanged task head, known fitting references and already opened development requests only. Stop on any source hash, row, prediction or reserve-separation mismatch. Record per-class reference counts and the100-reference cap. The head's92.37%known accuracy and uneven reference coverage remain potential confounds.
2. **Define capability support before reviewing examples.** Specify top-level actions, relevant objects, missing-context handling and nested-action policy. Distinguish authored interpretations of label names from official definitions. Do not use final-unknown label definitions or requests to shape this contract.
3. **Freeze a sample before inspection.** Up to10requests per development-unknown intent,20known errors,20known correct cases, selected by one predeclared hash. Preserve strata and actual counts. The error-enriched sample cannot estimate overall ambiguity or error prevalence.
4. **Staged blinding.** First show reviewers only opaque IDs, utterances and the supported capability contract, hiding source stratum, annotations, model answer, scores and neighbors. Lock supported/unsupported/ambiguous/context-missing judgments with rationale/confidence. Then reveal the original annotation and model/neighborhood evidence. Independent AI judgments are provisional and cannot establish human-validated ground truth or silently relabel the benchmark.
5. **One descriptive cached pass.** Record absolute nearest distance, predicted-class/competing-class distances and labels, classifier/neighbor agreement, neighbor reuse and a descriptive unfiltered ratio. Keep correct-supported, wrong-supported and unsupported targets separate. Error-ranking discrimination is not ID/OOD discrimination.
6. **Fixed outputs and stop.** Existing-score ranking/tradeoff curves, per-intent/group summaries and case review only. No new threshold fitting, density filter, ratio cutoff, score fusion, model/layer search or encoder training. One-hour cached-computation ceiling; stop after the declared audit regardless of findings.

## What each possible result permits

- **Integrity failure:** stop and repair provenance before interpreting anything.
- **Systematic contradiction or substantial review disagreement:** stop for task-definition review. A prospective tolerance such as10%ambiguous/disputed unknown audit cases may be an engineering escalation rule; it is not a validated statistical guarantee and must be fixed before review. Preserve original results and all disagreements.
- **Existing-score frontier appears useful but the calibrated point is poor:** investigate calibration prospectively. Do not report the best development cutoff as a deployed improvement.
- **Predicted-action evidence separates unknown cases consistently across development groups:** this may justify one separately frozen detector hypothesis. It does not validate that detector.
- **Local evidence mainly ranks supported errors, or results are inconsistent:** close or mark that hypothesis inconclusive. Do not infer that the encoder has no useful information, or immediately start training.

Repeated use of the same ten development unknowns is now a research risk. Any subsequent search needs a declared candidate budget and label-group validation; extra untouched development evidence may be necessary. The separate final groups remain for one consequential evaluation after choices are fixed, rather than repeated demonstrations that our current gate is weak.

## Verification record and practical meaning

The researcher independently checked direct-text relevance and negative evidence; the verifier independently challenged inference and protocol validity. They agree on a measurement audit, conditional decision branches, and no promised model gain. Root corrected the earlier research note's overbroad wording about Trust Score theory to Bayes-classifier agreement. Roles share the same host/filesystem with separate conversational contexts, not independent machines or human annotators.

The next step is stronger because several outcomes can teach us what to do or stop doing. It cannot guarantee a winning method,100%correct labels, zero pretraining exposure or universal unknown-request rejection. No new model or gate result is claimed in this research pass.
