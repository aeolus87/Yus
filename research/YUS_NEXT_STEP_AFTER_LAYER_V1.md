# Research decision after layer support v1

Status: research recommendation, not an executed or frozen experiment. No new scoring, training, threshold selection or reserved-data access in this research pass.

## Recommendation

Run one bounded **task-definition and local-support measurement audit** on already opened MTOP development requests before choosing another detector. Both independent roles recommend measurement first, with complementary emphasis: researcher on local classifier/neighborhood evidence; verifier on blinded action-support and ambiguity review. Roles are separate conversational contexts on the shared host/filesystem, not independent machines or human annotators.

The last result demonstrates failure of the calibrated cosine gate, not absence of useful information in the encoder. On original MiniLM, supported classification accuracy is92.37%, accepted wrong supported fraction6.41%, and macro unknown acceptance90%. Head errors, score behavior and root-label task definition all need distinguishing. The selected early-layer experiment is closed; no retrospective rescue or deletion of cases.

## Primary evidence checked

[Trust Score, NeurIPS2018](https://proceedings.neurips.cc/paper_files/paper/2018/hash/7180cffd6a8e829dacfc2a31b3f72ece-Abstract.html) compares a classifier's answer with local class support. The original density filtering matters; a nearest-example ratio is an adaptation. The paper includes weak/negative high-dimensional results. Its theory concerns agreement with the Bayes-optimal classifier under assumptions, not a guarantee that individual errors or unknown intents will be detected. An unknown far from all classes can still have a favorable distance ratio.

[DNNC, EMNLP2020](https://aclanthology.org/2020.emnlp-main.411/) supports learned query/example intent comparison using natural-language inference, including OOS evaluation. It involves training and pairwise comparison costs; it is not evidence that untrained label-description cosine will repair Yus.

[KNN-Contrastive Learning, ACL2022](https://aclanthology.org/2022.acl-long.352/) provides direct text-intent evidence for learned neighborhoods and density-based rejection. Its representation training prevents interpreting it as proof that a new posthoc distance formula will suffice.

[Hard-negative OOS data, LREC-COLING2024](https://aclanthology.org/2024.lrec-main.674/) explicitly studies unsupported utterances that resemble supported examples and finds them difficult; training with such examples can improve robustness in its settings. Synthetic negative quality and label validity remain concerns. It does not establish a gain on Yus or authorize arbitrary generated labels as ground truth.

[Self-supervision and discriminative OOS training, ACL2021](https://aclanthology.org/2021.acl-long.273/) constructs pseudo-outliers and trains an explicit unknown class. This is a concrete later training family, but realistic near-unknown examples and label noise matter. [ASoul, EMNLP2022](https://aclanthology.org/2022.emnlp-main.18/) cautions against hard pseudo-OOD assignments when generated features overlap supported classes. Do not begin another encoder run solely from an abstract claim.

[MTOP](https://arxiv.org/abs/2008.09335) was built for hierarchical semantic parsing. Root classification is an adaptation, so a blinded review should check whether individual utterances unambiguously imply an unsupported root action. Similar vocabulary alone does not invalidate withholding: creating a timer and modifying an existing timer can be distinct capabilities.

## Proposed audit, to freeze before execution

1. Use only original MiniLM block6 and its unchanged MTOP head/references. Exclude every reserved request and final-unknown label. No secondary-seed rescue or new encoder/layer search.
2. Freeze a reproducible sample: up to10requests per development-unknown root label, plus20known errors and20known correct requests. Hash sample before viewing text or neighbors; report actual coverage. Review supported capability definitions and top-level-action support without revealing model outputs or annotated root first. Mark ambiguous/context-dependent cases explicitly. Then reveal annotations/model/neighbors. Independent AI review is provisional evidence, not a substitute for validated human ground truth.
3. Make one cached-distance pass. Record nearest fitting neighbor, nearest fitting example in the model-predicted class, nearest competing-class example, class agreement and neighbor reuse. Predicted class always comes from the unchanged classifier, never the gold label. A descriptive same/other distance ratio is not a new deployed detector or a Trust Score reproduction.
4. Measure existing-score ranking and tradeoffs across a fixed declared set of retention levels, without selecting a new deployed cutoff. A single95%-retention point cannot establish whether there is no ranking signal or merely an unsuitable operating tradeoff. Any development-derived best point must be labeled exploratory, not deployable performance.
5. Report correct-supported, wrong-supported and unsupported cases separately, per unknown intent/group. Preserve all original labels/results; reviewed slices do not replace the primary benchmark. Stop after the measurement audit, with a one-hour cached-computation ceiling and no new threshold/model fitting, fusion or parameter search.

## Decision branches

If action definitions/annotations are unclear, repair the development specification explicitly and obtain suitable future confirmation evidence; do not silently repair the old benchmark. If local predicted-action evidence consistently separates cases that global similarity confuses, freeze one subsequent cheap detector hypothesis. If the existing representation yields weak measured evidence, consider explicit training on supported-versus-unsupported distinctions, using disjoint development label groups and validated negatives. None of these conditions proves a guaranteed fix.

The ten development-unknown labels have now informed research decisions. Repeatedly trying candidates until these labels look good risks overfitting. Preserve the separate final groups and official test for one consequential evaluation after choices are fixed. Additional untouched development material or nested label-group validation may be needed for a larger search.

This research pass selected a question worth answering, not a winning method. No100%success or universal reliability claim is possible from the current evidence.

Follow-up research and independent challenges are recorded in [pre-audit verification](YUS_PRE_AUDIT_RESEARCH_VERIFICATION.md). That review adds fitting-only instruction-token arithmetic as a measurement caveat; no pooling or gate was changed.
