# Action-verifier research: evidence supports a feasibility test, not a promised fix

Research only. No model inference, pair-head fitting, threshold search, encoder training or protected-data access was performed. This file is not an implementation authorization or an experiment freeze. It does not change the failed relative-support result or promote a model. Separate researcher context; no consultation with the verifier.

## Decision

Do not treat a tiny frozen-embedding same-action verifier as a literature-backed solution. The strongest directly relevant paper includes contrary evidence: a learned embedding relation network is weaker than joint token-level pair encoding. A small verifier remains a cheap, falsifiable hypothesis because the current embeddings expose some relative-class information, but the evidence does not show that this information suffices near the required operating point.

If authorized later, first test whether a fixed pair head generalizes across labels and requests, using only already permitted supported-label fitting material. Do not immediately integrate a verifier, manufacture negatives, retrain the encoder or open the reserved final intents. A successful pair test would motivate another experiment, not establish OOD rejection.

## What Yus already establishes

The frozen relative-support candidate improves request-weighted unknown rejection modestly, but fails the stated joint objective. At its independently sealed calibration point, useful coverage is 89.262% versus cosine's 88.244%, while accepted-wrong supported requests rise from 6.412% to 6.972%. Macro unknown acceptance remains 82.006%, and its intent-cluster improvement interval includes zero. Even its retrospective oracle cannot reach 10% macro unknown acceptance while preserving 87.744% useful coverage: the minimum remains 77.28%.

These results justify looking beyond these two scalar scores. They do not establish absence of information in the encoder, a causal action-versus-topic mechanism, or likely success of any learned pair head. The AI/source review leaves unresolved context and root-label/capability overlap; future claims must remain about source root-label membership rather than validated capability routing.

## Primary evidence, with incompatible protocols kept separate

### DNNC: strongest relevant evidence, including evidence against our proposed shortcut

[Paper, EMNLP 2020, Tables 4–5 and Sections 3–5](https://aclanthology.org/2020.emnlp-main.411.pdf); [authors' implementation](https://github.com/salesforce/DNNC-few-shot-intent).

Table 5, all-domain CLINC 10-shot: embedding RN-kNN gives 88.7% in-domain accuracy/73.7% OOS F1 at 18 ms; joint-token DNNC-joint gives 91.2%/81.6% at 41 ms (V100, batch one). This is contrary evidence to assuming a tiny frozen-feature matcher reproduces cross-encoding benefits. Its adapted encoders, NLI transfer and OOS-informed threshold selection differ from Yus; neither quality nor latency transfers directly.

### Semantic labels: useful low-shot results, explicit rejection tradeoffs

[USLP, 2021, Tables 1–2](https://aclanthology.org/2021.nlp4convai-1.2.pdf).

USLP uses RoBERTa-base request/semantic-label entailment. CLINC-small experiments include 100 OOS training examples and five runs. At 1-shot, USLP-T-A gives 71.83% in-domain accuracy/70.14% OOS recall, versus CLS-T's 51.56%/0%. On adapted SGD, 1-shot long descriptions improve accuracy 67.76% to 76.24%, but reduce OOS recall 84.58% to 77.20%. Its fixed threshold is 0.01. This supports semantic supervision with real tradeoffs, not untrained label-description cosine or guaranteed rejection gains. Descriptions can omit distinctions; label names are not validated service specifications.

### Reconstruction regularization: relevant representation evidence, modest and inconsistent gains

[EMNLP Industry 2024, Table 1](https://aclanthology.org/2024.emnlp-industry.68.pdf).

The authors add an autoencoder reconstruction objective during encoder fine-tuning. On CLINC, CE versus CE+AE OOS AUPR is 0.916±0.007 versus 0.918±0.004, with classification unchanged at 95.8%. StackOverflow AUPR improves 0.822±0.053 to 0.849±0.050 while classification falls 91.2% to 90.9%. MTOP AUPR improves 0.869±0.018 to 0.899±0.039 with classification 97.0% in both. These are their models, splits and OOS distributions; neither AUPR nor its class prevalence matches our macro-FAR target. The paper motivates testing representation objectives later, but does not support a frozen pair checker or universal no-loss benefit.

### Differential generation: action distinctions are useful, closed-set gains are not rejection evidence

[Clear Up Confusion, COLING 2025, Tables 1–2 and Section 4](https://aclanthology.org/2025.coling-main.151.pdf).

The method generates synthetic utterances with Llama-3-8B-Instruct using confusing-label guidance and feedback, then fine-tunes RoBERTa-base. MiniLM is used for discovering ambiguity, not as the final frozen verifier. Their 10-shot accuracies are 89.67% BANKING77, 87.51% HWU64 and 94.75% CLINC150; the listed RoBERTa-base baselines are 84.27%, 82.90% and 91.55%. These are closed-set intent accuracies, not unknown-action rejection results. The process uses generation, filtering and additional training. It supports careful distinction-aware data construction as a future direction, not deployment guarantees or automatic acceptance of generated negatives.

### Hard negatives: relevance and label-validity risks

[Generating Hard-Negative OOS Data, LREC-COLING 2024](https://aclanthology.org/2024.lrec-main.674/) evaluates five generated hard-negative OOS datasets against three intent classifiers and finds these negatives harder than ordinary OOS. It supports evaluating near-known unsupported actions rather than only unrelated topics. Generated labels still need validation.

[ASoul, EMNLP 2022](https://aclanthology.org/2022.emnlp-main.18/) explicitly identifies noise from assigning hard unknown labels to pseudo-outliers that overlap supported classes. A nearest different-root example is a valid different-root training pair under our dataset task; it is not automatically an unsupported request or contradictory service requirement. Negation, timer reset/extension, nested actions and incomplete context are particular risks here.

## Why cross-encoders and frozen pair features are different experiments

A cross-encoder can attend jointly to token-level action words, arguments, negation and context. A head on two fixed 384-dimensional vectors can only exploit information retained in those vectors. More pair-head parameters cannot recover distinctions already discarded by independent encoding and pooling. This is a mathematical information constraint, not proof that our vectors discard the relevant information.

A symmetric feature vector such as phi(u,v)=[abs(u-v),u*v] supports same-root matching. It is not an entailment representation: same-action equivalence is symmetric, while entailment need not be. Pair accuracy on familiar labels can reflect topic/class memorization. Holding out messages alone does not establish generalization to new action labels.

Retrieval adds another ceiling. Restricting checks to the predicted class can reinforce head mistakes; unrestricted top-k can miss the correct reference; taking the maximum across many references increases accidental matches. All-pairs accuracy does not establish end-to-end useful coverage or OOD FAR. Reference count, retrieval rule and aggregation must be frozen before a system experiment.

## Evidence-ranked recommendation

The strongest prior evidence for genuine pairwise intent discrimination favors adapted cross-encoders, but their extra encoder passes and model state are incompatible with assuming Yus's present serving budget. Label-conditioned entailment reduces the number of comparisons but still introduces a trained pair encoder and specification dependence. Neither is a drop-in recommendation.

The frozen tiny head has weaker quality evidence but much lower experimental cost. Test it only as an information-availability probe. Keep action-specific encoder training, generative negatives and reconstruction regularization behind that evidence gate. Do not combine these changes in one attribution claim.

## Smallest discriminating experiment, proposal only

Use original MiniLM block-6 cached vectors and the 18 supported MTOP fitting labels. Keep all ten development-unknown and ten final-unknown labels out of pair-head fitting; do not access official test. Freeze three hash-defined label folds of six labels each. Each run trains on pairs from 12 labels and measures pair discrimination on six labels absent from pair-head training. This is label-transfer validation, not an OOD detector evaluation.

Within each label, hash canonical groups into disjoint anchor/reference sets before creating pairs; no message may leak between pair-training and pair-evaluation folds. Training uses fixed balanced pairs: same-root positives and different-root negatives, with half the negatives selected randomly and half by nearest cross-label cosine using training-fold data only. Cap at 20,000 pairs/fold. Test pairs use a fixed analogous construction within held-out labels, with category-stratified reporting; never tune the mining rule against test pairs. Preserve ambiguity flags and source roots.

Prefer the cheapest first probe: raw cosine versus one linear logistic pair head on the fixed 768-dimensional symmetric features, with 769 parameters. No label IDs, raw class logits, label descriptions or source metadata enter the head. A possible bounded choice is C=1, max_iter=5000, no grid; exact optimization and calibration splits require agreement and a separate freeze before execution. Nonconvergence blocks a scientific negative conclusion. A 768→64→1 ReLU MLP would add 49,281 parameters and test a different capacity hypothesis; it is an alternative requiring separate authorization, not a fallback to run if the linear probe disappoints.

Report label-held-out pair AUROC and negative-pair acceptance at an independently fixed 95% positive-pair retention threshold. Calibration positives must use separate canonical requests from evaluation positives. Because different-label validation pairs are not unknown requests, neither metric is OOD FAR. Pair bootstrap must cluster on reused messages, with label-cluster sensitivity; treating pair rows as independent would exaggerate certainty.

Predeclare an exploratory advance gate: mean AUROC improvement >=0.05 and negative acceptance reduction >=0.05 at the specified positive retention, with favorable direction in every label fold. These practical thresholds are chosen to demand a substantial effect before integration, not statistical power guarantees. Failure closes this architecture/feature recipe. Passing only authorizes proposing a separately frozen request-level gate comparison; it does not spend reserved final labels or establish a new method win.

Budget: cached features only, three linear fits under the proposed folds, <=1 CPU hour, no paid APIs or encoder updates. Linear-head state is approximately 3 KB float32 before metadata; the unapproved MLP alternative would require approximately 197 KB. Deployment adds these parameters rather than preserving exactly the old total. Linear pair scoring costs O(384) operations per candidate, but retrieval and candidate count remain material. No batch-one runtime promise is possible without a later full-handler measurement. The original reference bank remains necessary unless explicitly redesigned.

## Stop rules and unresolved evidence

No experiment was run for this note. A failure would constrain the chosen frozen features/head/training budget, not all pairwise learning. A success on pair labels can still fail unsupported-request rejection, especially near one well-supported class. Ambiguous root annotations remain task uncertainty, not evidence to remove cases. Previously inspected development labels have already influenced method choices; internal folds mitigate immediate memorization but do not restore fresh confirmation. Keep the reserved labels and official test unopened until one consequential request-level protocol has been chosen and sealed.

No result guarantees 100% reliability, unchanged latency, preserved accuracy or lower OOD acceptance. Existing negative studies remain part of the record.
