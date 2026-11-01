# After the failed pair probe: diagnose learning, qualify supervision, then consider distillation

Research only, 1 November 2026. No models were fitted or scored, no protected requests were accessed, and no implementation or promotion follows from this note. Read alongside `benchmarks/PAIR_PROBE_V1.md` and the closed source-bound probe artifacts. Paper results below use different tasks, models, training data and metrics; they are not comparable Yus benchmark scores.

## What failed, and what did not

The linear pair head improves mean AUROC beyond both raw and affine cosine, but fails its prespecified five-point negative-acceptance reduction screen. Absolute mean AUROC is .57981 and negative-pair acceptance remains 94.521%. This supports a narrow conclusion: the frozen vectors plus this linear, regularized feature recipe do not supply adequate discrimination at the selected positive-retention point.

It does not establish a capacity ceiling, prove that pooled vectors lost all action information, or show that another loss will succeed. It also does not measure request-level unknown acceptance. All original encoders, classifiers and closed conclusions remain unchanged.

## Diagnosis: observed facts versus candidate explanations

**Observed sampling conflict.** Each anchor's positive is a hashed same-root example, while its negative is the highest-cosine other-root example. Thus labels are deliberately conditioned on the baseline similarity. Affine-cosine slopes are negative in every fold, approximately -3.36/-3.81/-3.47. Reversal is learned from this distribution; it is not a general recommendation that similarity should mean different actions.

**Observed class heterogeneity.** Raw cosine already ranks some labels well. CREATE_ALARM .90667 and SNOOZE_ALARM .89965 become .09000 and .13149 under the head; the affine control also reverses these classes. Other labels improve enough to hide these losses in fold means. A single global comparator has not learned reliable new-label behavior. The pattern is compatible with conflicting class-specific geometry, not proof of any one mechanism.

**Observed operating-point failure.** All fold-average effects favor the head, but the negative-acceptance gain versus control is only 3.061 points. Calibration sensitivity includes no benefit at its lower percentile. Better average ranking therefore does not establish adequate tail separation or stable retention across categories.

**Regularization remains unresolved.** Each training fold has about 1,000 pair rows and 768 features. C=1, no scaling, correlated reference reuse and differently scaled absolute-difference/product coordinates define one effective regularization regime. Fits converge in 4–10 iterations; convergence demonstrates the optimization stop condition, not lack of underfitting or optimal statistical regularization. No training-versus-held-label learning curve or regularization ablation was run. Do not diagnose insufficient optimization or overfitting as established facts, and do not reopen the closed probe by changing C.

**Representation identifiability remains unresolved.** The feature vector contains coordinatewise absolute differences and products, but no learned cross-coordinate or joint-token interaction. Fixed normalized pooling may discard useful distinctions; a head cannot recover information absent from its inputs. Conversely, nonlinear information might remain. The experiment cannot distinguish these cases. Label-disjoint folds help detect class memorization, but reference counts and competing-label counts differ between training and evaluation.

**Semantic supervision is provisional.** Same source root is not necessarily operational equivalence or bidirectional entailment. Context omissions, nested actions and root/capability overlap remain documented. None is a reason to silently drop cases. The shared instruction/pooling issue is untested and cannot be asserted as the cause.

## Evidence-ranked paths without an extra serving encoder or pair head

### 1. Cross-encoder teacher, single-vector student: strongest relevant transfer mechanism

[DNNC, EMNLP 2020, Table 5](https://aclanthology.org/2020.emnlp-main.411.pdf) is direct intent evidence: all-domain CLINC 10-shot embedding RN-kNN gives 88.7% in-domain accuracy/73.7% OOS F1; joint-token DNNC-joint gives 91.2%/81.6%. Their V100 batch-one latencies are 18/41 ms. This favors investigating token interaction, not assuming a small frozen head reproduces it. Adapted encoders, NLI transfer and OOS-informed thresholds differ from our setup. The teacher must demonstrate useful action discrimination locally before its scores are treated as supervision.

[Augmented SBERT, NAACL 2021](https://aclanthology.org/2021.naacl-main.28/) labels additional sentence pairs with a cross-encoder to improve a separately encoded student. It specifically identifies pair selection as important. This provides a training-only-teacher route: discard the teacher at deployment. It does not establish intent-OOD gains or validate synthetic action labels. Random positives versus maximally similar negatives should not become the only training/evaluation distribution merely because they are convenient.

[Margin-MSE, Hofstatter et al.](https://arxiv.org/abs/2010.02666), Table 3, studies MSMARCO passage ranking. Six-layer DistilBERT-DOT nDCG@10 rises .373 to .388 with single-teacher T1; ColBERT rises .417 to .431. The loss matches teacher versus student positive-minus-negative score margins. Matching relative margins removes shared additive offsets, but still requires compatible or prospectively calibrated margin scales. This is retrieval evidence, not open-intent evidence. Better relative ranking does not guarantee calibrated absolute membership or rejection tails.

For Yus a later student objective could combine supported-root classification with a fixed teacher-margin term:

`CE(W h(x)+b, y) + lambda * ((sS(a,p)-sS(a,n))-(sT(a,p)-sT(a,n)))^2`.

Keep the same six-layer encoder, pooled width and ordinary final probe; discard the teacher and all training-only scoring modules. This is a proposal, not a chosen loss weight or promised result. A weak or semantically misaligned teacher can reinforce precisely the distinctions we need to avoid.

This is not an untested family for Yus. TOKEN_MATCHING_V1 already tested token-MaxSim training into pooled serving at six layers, 400 steps and three seeds without improvement. Three-layer compression also tested probability/pooled-feature distillation without success. The distinct hypothesis here is a locally validated joint-token action teacher transferred to an unchanged six-layer student, without concurrent compression. Those prior negatives constrain short local recipes; they do not establish that validated teacher transfer works or cannot work.

### 2. Improve dual-encoder training before declaring independent encoding inadequate

[Menon et al., ICML 2022](https://proceedings.mlr.press/v162/menon22a.html) distinguish representation capacity from training limitations in neural ranking. Their theory requires sufficiently large embedding dimension; experiments show dual encoders can learn spurious correlations and benefit from distillation on MSMARCO/Natural Questions. This argues against declaring our 384-dimensional encoder fundamentally incapable from one linear probe. It does not guarantee sufficient capacity at our exact dimension, budget, root-label task or OOD target.

[CPFT, EMNLP 2021, Table 2](https://aclanthology.org/2021.emnlp-main.144.pdf) combines contrastive/MLM pretraining with CE/SupCon fine-tuning. RoBERTa-base CLINC 10-shot accuracy is 94.18% versus the listed classifier's 91.55%; HWU is 87.13% versus 82.90%. It uses 80,782 pretraining utterances and hyperparameter selection. These are closed-set few-shot accuracies, not rejection guarantees. It supports train-time representation adaptation, but does not validate our current positive/negative construction or justify repeating an already tested hybrid without a distinct hypothesis.

### 3. MiniLM relation distillation: useful compression evidence, not interchangeable with action transfer

[MiniLMv2, Findings ACL 2021, Table 1](https://aclanthology.org/2021.findings-acl.188.pdf) distills query/query, key/key and value/value relations. Its 6x384, 22M BERT-base-teacher student has an eight-task development average of 78.2, versus teacher 81.5; RTE is 68.9 versus 68.6. These mix task metrics, not intent/OOD scores. Students are randomly initialized and trained for 400,000 steps on broad corpora using eight V100s. This is not evidence that a short local repair will work. More importantly, a joint query/reference teacher has cross-input attention blocks absent from independent student inputs; directly equating their attention matrices is not a valid drop-in adaptation.

### 4. Targeted semantic contrasts: no serving expansion, but explicit regression risks

[Intent Semantic Toolkit, ACL 2024, Tables 3–4](https://aclanthology.org/2024.acl-long.33/) directly tests negation/implicature. Action-object retrieval plus generated hard positives/negatives fine-tunes INSTRUCTOR for one epoch, batch eight, learning rate 4e-6. INSTRUCTOR-large hard original-triplet accuracy rises 23.4→51.1, but implicature binary accuracy falls 73.9→73.6. INSTRUCTOR-base original k-means falls 83.8→83.3 despite triplet gains. Prompt combinations were selected on development data. This supports targeted training and explicit regression checks, not guaranteed open-intent rejection or transfer to MiniLM. Negation and unknown membership are different targets.

[Learning Robust Negation Text Representations, 2025, Table 2](https://arxiv.org/html/2507.12782v1) fine-tunes MPNet with generated negation/hedging contrasts. NevIR rises 8.10 to 40.56, while the 16-dataset general average falls 60.73 to 57.27 and retrieval 48.46 to 34.61. This demonstrates train-time semantic sensitivity and material regressions. Negation is only one action-relevant phenomenon; deleting, extending, querying and creating are not universally reducible to it. Generated contrasts require validation, and teacher/generator agreement does not create independent evaluation truth.

## One next experiment recommendation: qualify one teacher before student training

The next decisive prerequisite is a **separately frozen, development-only joint-token teacher qualification study**, not another frozen-head variant or a large distillation panel. It should answer whether a specified local teacher provides better valid same-root supervision at the operating region that failed. A generic NLI or STS model's reputation is insufficient.

Before execution, pin one local joint-token model/checkpoint, its license, pair-input convention and any permitted fitting-only adaptation budget. If adaptation is required, keep label-group withholding and utterance endpoints disjoint as before. Model choice and adaptation are not authorized by this note. An NLI-initialized but unadapted model failing would constrain that teacher, not all token interaction.

Keep the closed mined-pair probe intact as historical evidence. For a new qualification protocol, explicitly stratify same-root examples and both random and similarity-matched different-root examples; separate these metrics rather than choosing the most favorable mixture. Define construction from fitting labels and freeze it before teacher scores. Never generate or edit labels to match teacher outputs. Retain known ambiguity flags and inspect a hash-selected, score-blinded sample of crucial positive/negative distinctions before treating scores as training targets.

Require held-label improvement over the affine-cosine control in ranking **and** negative acceptance at fixed positive retention, without severe per-label reversals. State exact effect gates and sample-size limitations in the later brief. If the teacher has no useful advantage, stop: there is no demonstrated signal to distill. If it passes, propose a separate matched student study comparing ordinary supervised adaptation with the same adaptation plus teacher margins, under equal exposure and serving architecture. No combined teacher/student success claim follows automatically.

This prerequisite may require additional offline computation, but no teacher is deployed. A short timed pilot and a hard local budget must precede adaptation; do not borrow paper GPU timings as M4 estimates. If no suitable local teacher fits the agreed budget/license, report that limitation rather than substitute paid inference or an unreviewed model. Retain all protected final labels and official test until one consequential request-level study is sealed.

## Boundaries of the recommendation

We have a plausible route to improved representations with unchanged deployed parameter shapes, not evidence of a smaller or faster model. New weights can change latency only empirically; existing reference/tokenizer/runtime costs remain. Distillation and targeted contrastive training can improve one semantic capability while harming supported accuracy, OOD rejection, typos or other domains. The adoption requirement can be no measured regression within declared tolerances; no finite experiment can promise universal absence of tradeoffs.

No extra MLP, C sweep, threshold, pooling change, additional scoring, encoder training or reserved-data access occurred during this research. No commit was made.
