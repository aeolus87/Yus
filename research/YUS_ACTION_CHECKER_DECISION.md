# Action checker: research decision before implementation

Research only, 1 November 2026. Baseline commit: `18f8d41`. No model training, feature generation, candidate evaluation or protected-final inspection is authorized by this note. The user requested deeper evidence before applying a fix.

## What changed in our reasoning

The earlier explanation, “resemblance rather than action understanding,” is a useful hypothesis, not an established sole cause. Existing scalar gates fail the declared operating target. That does not prove that all information in the encoder is inadequate, or that a learned pair checker can recover it. The source audit also documents ambiguous/context-dependent requests and capability-contract disagreements that architecture alone cannot adjudicate.

The closest direct evidence cuts against assuming a cheap solution: [DNNC](https://arxiv.org/html/2010.13009v1) finds joint query/example encoding stronger than embedding relation matching, with higher serving cost. See the researcher report for the measured comparison. This does not establish the outcome for Yus.

## Additional leads and reasons not to adopt them yet

- [Autoencoder regularization](https://aclanthology.org/2024.emnlp-industry.68.pdf), Table 1: MTOP OOS AUPR .869→.899, intent accuracy 97.0→97.0. StackOverflow accuracy instead drops 91.2→90.9. It fine-tunes BERT-base with max pooling, uses an entire timer domain as MTOP OOS, and is sensitive to loss weighting. It is a training-objective lead, not evidence of our required operating point or no tradeoffs.
- [Frozen MiniLM multi-cluster boundaries](https://arxiv.org/html/2607.07974v1), Table 2: at 75% known CLINC intents, OOS F1 87.10 versus DA-ADB 86.00, but known F1 66.32 versus 88.43. Section 4.5 uses OOS validation to choose boundary width; overlap wording is unresolved, not established leakage. Sections 3.1/4.2 describe SmolLM-135M router/experts, while later prose inconsistently says MiniLM. Gate-only size must not be presented as full-system size. This is distinct from previously reviewed MOGB.
- [DROID](https://arxiv.org/html/2510.14110v1) uses two encoders plus a small trainable classifier. Its 1.5M trainable-parameter headline excludes the encoders. It is not evidence for a smaller total Yus model.
- [Hard-negative generation](https://aclanthology.org/2024.lrec-main.674/) supports training on confusing unsupported examples. [ASoul](https://aclanthology.org/2022.emnlp-main.18/) identifies the opposing risk: generated negatives can overlap supported meanings. Generated examples require label review and cannot become independent evaluation evidence merely because a second AI checks them.
- [Differential generation](https://aclanthology.org/2025.coling-main.151/) explicitly considers confusing label pairs and refines generated examples. Its fine-grained classification results do not establish open-set rejection at Yus's useful-answer target.

## Recommended next decision, not an implemented fix

Start with a bounded **feasibility experiment**, not an assumed replacement: determine whether one small learned comparison on cached embeddings can separate same-label from different-label requests when entire fitting intents are withheld from learning the comparison. A success would justify a later routing experiment; it would not establish arbitrary-unknown rejection.

The researcher proposes a small nonlinear head; the verifier proposes an even cheaper linear head. These are different candidate designs, not two approved runs. Prefer the linear probe first to minimize complexity; its failure would constrain that linear recipe only. Exact folds, sampling and pass criteria still require one agreed protocol before execution.

Before any experiment, seal one design, a simple comparison baseline, label-group folds, reference retrieval, pair sampling, training budget and acceptance criteria. Hold out utterances before constructing pairs: random pair splits leak repeated sentences. Exclude self-pairs and canonical duplicates. Fit transformations, retrieval banks and all learned components inside each training fold. Balance by intent/query, not millions of correlated pairs. Treat same-root as a provisional corpus relation, not verified operational equivalence. Do not mine examples or define capabilities using protected final intents.

Use the existing fitting partition for the first grouped probe. Existing development outcomes are already inspected and can only support exploratory follow-up. Known-intent withholding is a proxy for novel-action generalization, not a substitute for genuinely unseen unknown categories. Do not open final reserves to select an architecture.

If the cheap probe fails its preregistered criteria, close it. Do not add heads, losses, pooling variants or thresholds until something wins under the same experiment name. If it passes, separately preregister a full request-level gate comparison. A pair classifier's accuracy does not imply good query-level rejection, especially after selecting the maximum score over many references.

The initial probe reports pair discrimination on withheld labels and dependence-aware uncertainty. In the later request-level gate study, measure correct accepted answers, accepted wrong answers, macro and micro unsupported acceptance, per-group effects, parameter/artifact bytes, memory and full-handler median/tail latency. Any extra inference computation must be counted, even if it introduces no second encoder. State uncertainty and any tolerance explicitly; absence of a statistically significant regression is not proof of equivalence.

## What “no tradeoffs” can mean honestly

It can be an adoption requirement: retain the current system unless a candidate meets every declared quality and resource constraint. It cannot be promised before testing, or established for every future utterance by finite benchmarks. [OOD learnability theory](https://arxiv.org/abs/2404.04865) gives impossibility results under some settings and positive results under additional assumptions; it does not say every practical detector is doomed. A score calibration method also cannot manufacture missing distinguishing information.

Researcher and verifier reports accompany this decision. Their separate contexts provide independent scrutiny, not independent laboratories, human semantic validation or independently reproduced paper results.

Independent review completed: the researcher checked the central pair-learning evidence and accepted this decision; the verifier checked the methodology and primary-source limitations and found no remaining blocker to publishing this research note. Their detailed reports are [research](YUS_ACTION_VERIFIER_RESEARCH.md) and [challenge](YUS_ACTION_VERIFIER_CHALLENGE.md). Alternative sketches in those reports remain proposals, not sealed settings.
