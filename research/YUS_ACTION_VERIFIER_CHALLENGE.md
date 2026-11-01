# Challenge to a tiny frozen-embedding action verifier

Date: 2026-11-01. Independent adversarial research review. No model training, detector fitting, request scoring, protected-final access or benchmark relabeling was performed. This is a recommendation, not a frozen experiment or validated fix.

## What the existing evidence warrants

[Relative support v1](../benchmarks/RELATIVE_SUPPORT_V1.md) found additional ranking information, but its fixed gate still accepted 82.006% of unknown intents on a macro basis and increased accepted supported mistakes. Even its retrospective oracle cannot preserve the declared useful floor while reducing macro unknown acceptance to 10%. This rejects that scalar recipe on the inspected development task. It does not show that a learned function of the embeddings will succeed, nor that the embeddings lack the required information.

The prior audit has 17 flagged unknown cases and one additional corpus-unknown case that both AI reviewers regarded as supported under an authored capability contract. Source integrity checks did not resolve semantic/context uncertainty. A verifier trained from root equality would learn **corpus-label agreement**, not independently validated action equivalence. Keep that distinction in the task name and conclusions.

## Evidence that must not be conflated

**DNNC is not a tiny head on cached sentence embeddings.** Its matching function jointly encodes the query and example through BERT self-attention, then applies a binary classifier; it transfers NLI and trains the matching model. Tokens can interact before pooling. A head receiving two independently cached 384-dimensional vectors cannot recover token distinctions those vectors discard. DNNC supports learned comparison as a family, not the proposed computational shortcut. Its retrieval acceleration is another component whose cost and recall require accounting. [Zhang et al., EMNLP 2020, §§3.1–3.4](https://aclanthology.org/2020.emnlp-main.411.pdf).

Its all-domain 10-shot Table 5 gives RN-kNN OOS F1 73.7 versus DNNC-joint 81.6, with V100 batch-one latency 18 versus 41 ms. Its in-domain accuracy includes rejection losses, and its threshold maximizes an ID-plus-OOS development objective. These are not our forced-choice accuracy, ID-only retention calibration, or Mac latency.

**Sentence-BERT supports the efficiency distinction, not guaranteed equivalence.** Independently encoded sentence vectors enable cheap comparison, whereas joint pair encoding requires a forward pass per pair. Its embeddings are trained with sentence-pair objectives. A frozen-vector experiment tests what remains accessible in one existing representation; it is not an SBERT/NLI reproduction. [Reimers and Gurevych, EMNLP 2019](https://aclanthology.org/D19-1410/).

**SetFit also updates the representation.** It first contrastively fine-tunes a sentence transformer and then fits a classification head. Its few-shot results are not evidence that an untouched embedding plus a tiny pair head suffices. [Tunstall et al., 2022](https://arxiv.org/abs/2209.11055).

**A frozen-encoder system can still be large and use extra supervision.** DROID uses USE plus a domain-adapted TSDAE, trainable branches/classifier, and synthetic/open-domain outliers. Its approximately 1.56M trainable parameters exclude both inference encoders and earlier TSDAE adaptation. The text has unresolved protocol tensions: ID-only threshold calibration is described alongside a table note referring to open-domain validation calibration; held-out-intent training entries also need explanation. These are reproducibility questions, not established leakage. Do not use its headline to promise a tiny total system or reproduce its claimed gains with one frozen MiniLM. [DROID, §§III–IV](https://arxiv.org/html/2510.14110v1).

**Exact-backbone evidence still has tradeoffs.** The recent MiniLM multi-cluster paper uses OOS validation to tune a boundary parameter; its discussion of overlap with OOS test samples is ambiguous. Different plotted distributions do not establish sample independence. Its CLINC 75%-known result improves OOS F1 to 87.10 versus DA-ADB 86.00, but known F1 is 66.32 versus 88.43. The full cascade describes SmolLM-135M router/experts and approximately 160M parameters in §§3.1/4.2, while another passage calls the router/experts MiniLM. Resolve this implementation inconsistency before making total-cost claims. A small gate is not the whole classifier. [Xu et al., 2026, Table 2 and §§3.1, 4.2, 4.5](https://arxiv.org/html/2607.07974v1).

## Why a no-tradeoff guarantee is unavailable

A deterministic scorer cannot distinguish two inputs mapped to identical available features when their desired outcomes differ. Even distinct features may overlap statistically, and ambiguous text may not determine a unique label without context. More expressive heads can overfit known labels or dataset style rather than resolve that limitation. Formal OOD learnability results require distributional conditions and include impossibility regimes; they are not proof that this particular task is impossible. [Fang et al., JMLR 2024](https://jmlr.org/papers/v25/23-1257.html).

MTOP was designed for hierarchical semantic parsing. Equal roots are weak supervision for an adapted pair task; different roots need not imply incompatible operational capabilities. Hard pseudo-OOD labels can introduce noise when generated negatives coincide with supported intents, as ASoul explicitly motivates. More negatives do not automatically create better ground truth. [MTOP](https://arxiv.org/abs/2008.09335), [ASoul](https://aclanthology.org/2022.emnlp-main.18/).

## Dealbreakers for a proposed pair experiment

- Randomly splitting generated pairs while the same utterances appear on both sides of train and validation. Split canonical endpoint groups first, then construct pairs.
- Counting quadratic pair expansion as additional independent evidence. Reused anchors, references and intents induce dependence.
- Calling known-label validation “unseen-intent” validation, or fitting a task head on labels later described as wholly withheld.
- Mining negatives using the ten inspected development-unknown labels and then presenting those labels as confirmation. They have already influenced research and scalar selection.
- Using the 82 AI-both-unsupported cases as independent truth, dropping the 17 flags, or silently replacing corpus labels with authored capability judgments.
- Selecting architecture, pair features, negative mining, reference count, aggregation and threshold from the same development outcomes.
- Reporting pair AUROC as request-level rejection. The retrieval rule, number of candidates, max aggregation and ID calibration can change false acceptance substantially.
- Claiming unchanged serving cost because the encoder is frozen. Pair-head operations, reference storage/retrieval and any second encoder or cross-encoder still count.
- Opening official MTOP test or final-unknown groups to decide whether this family is worth pursuing. Those remain reserved.

## Minimum useful next experiment

Start with a **class-disjoint pair-decoding feasibility probe**, not another claimed gate repair. It can be informative without producing a deployable improvement.

1. Use only original MiniLM block-6 cached fitting vectors and corpus root labels. Preserve the existing request classifier, pooling, references and all old results. The probe must be described as predicting root equality, not human-validated same-action meaning.
2. Hash the 18 fitting root labels into 12 pair-training and 6 pair-validation labels before fitting. Construct pairs independently within each partition. No endpoint, canonical group or label crosses partitions. Do not use calibration, development-OOD, reviewed-case status or reserves for fitting or model selection.
3. Predeclare one small symmetric model: fixed-C logistic regression on `[abs(u-v), u*v]` for normalized 384-dimensional vectors, 768 coefficients plus bias. No nonlinear head, alternate features or C search. This is an intentionally limited accessibility test, not a reproduction of DNNC.
4. For each anchor, choose one different-canonical same-root example and one other-root example by a fixed rule. If using nearest-other hard negatives, mine only within that partition and exclude self/duplicate endpoints. Record anchor/reference reuse and class counts. Do not try alternative mining after outcomes.
5. Freeze pair-generation seeds and one evidence screen before training. For example, require held-label macro balanced accuracy at the fixed 0.5 classifier probability cutoff to exceed a declared practical threshold and report every held label, plus paired ranking against cosine. Such a threshold is an engineering screen, not confirmation; do not invent it after seeing the six validation classes.
6. Report pair-level confusion, positive/negative rates and per-label/anchor summaries. Uncertainty must respect endpoint and label dependence; a binomial interval over all expanded pairs would be misleading. Six held labels cannot characterize arbitrary future intents.

If this fixed probe fails or is heterogeneous, archive it and stop; do not infer impossibility or immediately fine-tune the encoder. If it shows consistent out-of-label signal, a **separate** protocol may test one request-level retrieval/gating rule with independently calibrated cutoffs and explicit computational cost. Pair success does not authorize final-set access or gate promotion.

For request-level confirmation, first resolve the intended target: corpus-root membership or operational capability support. The latter needs a validated contract and appropriate human assessment. Reserve a genuinely new development selection budget and then one final evaluation. Existing MTOP development unknowns can support disclosed diagnostics only; official test and final-unknown groups have not been used for model scoring and must stay protected until the consequential design is sealed.

## Decision

The cached pair checker is plausible as a cheap **feasibility probe**, not a reliable fix established by NLI literature. No current source warrants promising zero useful-answer loss, low unknown acceptance and unchanged cost simultaneously. Keep one model, one pair recipe, one held-label probe and an explicit stop; defer encoder training, cross-encoding, mixtures and compression until that narrower question produces interpretable evidence.
