# Deeper Yus research: separate answer quality, support and training geometry

## What the evidence changes

The most useful lead is that our stronger classifier and its current rejection rule are not automatically a good pair. This is a research hypothesis supported by diagnostics, not a proven cause or new architecture. We should test cheap scoring changes before spending another training panel, while preparing a clean disposable-projector ablation for a stronger representation.

An independent researcher reviewed primary papers; an independent verifier analyzed the saved arrays without seeing the researcher's conclusions. Root reproduced the main diagnostics in [a runnable analysis](../scripts/analyze_hybrid_rejection_geometry.py), with [numeric output](hybrid-rejection-diagnosis-v1.json). All analyses here are post-outcome on already inspected data. No threshold, weight, default model or prior frozen conclusion changed.

HWU64 hybrid adds 27 correct predictions across the three repeated runs but rejects 35 additional correct predictions, leaving eight fewer useful answers. These are repeated evaluations of 1,076 requests, not 3,228 independent cases. More specifically: hybrid fixes 78 classifications and breaks 51. Its gate retains 48 fixes, while SupCon's gate retained 35 breaks, giving 13 extra useful answers. On cases both answer correctly, the changed gate loses 41 acceptances and gains 20, losing 21 useful answers. Net: 13−21=−8.

The useful-answer difference is −0.248 percentage points, with paired case/group 95% interval [−1.177,+0.651]. Thus the frozen nonregression rule fails, but statistically established harm is not demonstrated. Supported acceptance falls −0.960 points, interval [−1.860,−0.062]. These intervals condition on the trained models and frozen thresholds; they exclude calibration-sample uncertainty.

There is also operating-point sensitivity. Each model keeps 522/549 calibration requests. That cohort contains 516 canonical groups. A new exploratory 1,000 paired calibration-group resampling exercise, holding the inspected test fixed, gives useful-answer difference percentiles [−1.363,−0.093,+1.146] points. These are conditional sensitivity percentiles, not a fresh population confidence interval or a new-method result. The 5% tail is supported by only about 27 rejected calibration rows.

## A concrete clue from swapping the two jobs

Keep the classifiers and all old detector thresholds unchanged. Offline useful-answer fractions:

- SupCon answers, SupCon gate: 87.515%.
- Hybrid answers, hybrid gate: 87.268%.
- Hybrid answers, SupCon gate: 88.166%.
- SupCon answers, hybrid gate: 86.865%.

The swap improves hybrid's own useful coverage by +0.898 points, conditional interval [+0.216,+1.611]. Against the original SupCon system the gain is +0.651, interval [−0.031,+1.363]. This is a two-reader diagnostic, with no new OOS evidence, confirmation or serving-speed claim. It motivates investigating cheaper detector representations rather than deploying two readers.

Raw cosine scales differ, but each encoder has its own calibrated threshold, so scale changes alone cannot explain the failure. Hybrid familiarity has worse overall correctness ranking: per-seed ROC-AUC roughly 0.842–0.848 versus 0.869–0.877. However, at the same illustrative 1,016 accepted clean requests, hybrid selective error is lower, 6.923% versus 7.480%, thanks partly to better base classification. Therefore “the hybrid detector is worse everywhere” is not supported. Margin and maximum softmax probability rank hybrid's supported-input mistakes better in these inspected cases, around 0.91–0.92 correctness AUROC. That is not evidence of unknown-input rejection.

## Fifteen primary papers and what survives scrutiny

### 1. Selective Classification Under Distribution Shifts, TMLR 2024

[Paper](https://arxiv.org/abs/2405.05160). Distinguishes rejection under ordinary inputs, changed wording and changed labels. Raw top-two-logit margins are effective baselines in its vision experiments. For us, the cheap question is whether a classifier-derived score ranks errors better than nearest-example familiarity. It adds no encoder pass; text OOS benefits remain unproven. Margin ranking is invariant to a common positive logit scaling, not arbitrary feature shifts or class-dependent rescaling.

### 2. SIRC, ACCV 2022

[Paper](https://arxiv.org/html/2207.07506v3). Combines an answer-confidence signal with complementary feature information while trying to retain correct-versus-wrong separation. This directly matches the distinction between support and correctness. Its vision results also warn that an OOD detector can improve its nominal OOD score while worsening selective classification. We should reproduce a specified SIRC variant, not label an arbitrary weighted average “SIRC.” No text or Yus gain follows automatically.

### 3. How to Fix a Broken Confidence Estimator, UAI 2024

[Paper](https://arxiv.org/html/2305.15508v4). Studies posthoc confidence estimators across 84 ImageNet models; 58 have substantial improvement opportunities over MSP. Centered logit p-norm scores are relevant cheap controls. A fixed p=2 control is not the paper's tuned best result; most gains depend on development tuning and fallback. It studies selective error ranking, not a universal OOS guarantee.

### 4. ViM, CVPR 2022

[Paper](https://openaccess.thecvf.com/content/CVPR2022/html/Wang_ViM_Out-of-Distribution_With_Virtual-Logit_Matching_CVPR_2022_paper.html). Combines classifier logits with a feature residual outside a fitting principal subspace. It reports 90.91% average AUROC with BiT-S on four vision OOD datasets, versus 86.62% for its strongest listed baseline. This is evidence for complementary information, not a text benchmark forecast. Fit-only centering/PCA/scaling and development-only rank choices are essential. A residual score can hurt supported-error ranking, as the SIRC comparisons show.

### 5. TRUSTED, NeurIPS 2022

[Paper](https://proceedings.neurips.cc/paper_files/paper/2022/hash/70fa5df8e3300dc30bf19bee44a56155-Abstract-Conference.html). Textual OOD detection using hidden-layer information and statistical data depth; its reported study covers over 51k configurations and improves over 3 AUROC points. It supports checking intermediate representations. A single layer-three nearest-neighbor gate would be our adaptation, not a TRUSTED reproduction. Capturing extra activations/reference banks costs memory even if it shares the encoder pass.

### 6. KNN-Contrastive Learning for Out-of-Domain Intent Classification, ACL 2022

[Paper](https://aclanthology.org/2022.acl-long.352/). Directly relevant intent work: use learned neighborhoods and density-based novelty detection rather than assuming every class is a compact Gaussian region. Its full approach includes components beyond ordinary SupCon and a logistic head. A fitting-only local-positive/near-negative ablation would test alignment between training and serving neighborhoods. Hardest negatives can be ambiguous or mislabeled; mining all of them is not automatically helpful.

### 7. Reconstruction-regularized sentence transformers, EMNLP Industry 2024

[Paper](https://aclanthology.org/2024.emnlp-industry.68/). Adds an auxiliary autoencoder during training, discards it for inference, and uses class-based embedding statistics. The abstract's 1–4% improvement should not be read as universal. Table 1 CLINC OOS AUPR is 0.916±.007→0.918±.004, with 95.8% intent accuracy unchanged; the authors explicitly discuss the weak CLINC effect and limited samples per intent. This lowers its priority for our small intent regime. StackOverflow AUPR improves 0.822→0.849, while classification decreases 91.2%→90.9%; preserve that tradeoff.

### 8. Supervised Contrastive Learning, NeurIPS 2020

[Paper, §3](https://arxiv.org/html/2004.11362v5). Its training includes a projection network which is discarded before downstream classification. Our current direct-vector loss is a valid ablation, but does not exhaust that training design. A disposable projector can change learning while leaving the deployed encoder/head size unchanged. It is established prior art, not a newly invented Yus method.

### 9. Investigating the Benefits of Projection Head, ICLR 2024

[Paper](https://arxiv.org/html/2403.11391v1). Analyzes how preprojection features can retain variation lost deeper in a projection network, with controlled theory and vision robustness experiments. This motivates CE on raw h and contrastive learning on g(h). It does not prove our model currently has class collapse or guarantee text rejection improvements. The projector might absorb the contrastive task and leave h less suitable for the deployed cosine gate.

### 10. Decoupled Contrastive Learning, ECCV 2022

[Paper](https://www.ecva.net/papers/eccv_2022/papers_ECCV/html/5549_ECCV_2022_paper.php). Removes the positive contribution from the contrastive denominator. Its batch 32 CIFAR10 kNN result is 86.1% versus 82.2% for SimCLR at 500 epochs; this is vision pretraining, not intent classification. In our one-positive batches it changes per-anchor gradient weights, not each anchor's gradient direction. Different anchor weights can change the batch direction. Details below prevent treating a larger effective contrastive strength as a novel geometric improvement.

### 11. Semantics or spelling?, ACL Findings 2024

[Paper](https://aclanthology.org/2024.findings-acl.266/). Probes sensitivity of contextual word embeddings to tiny spelling changes and connects it to subword tokenization. It provides a plausible mechanism for our typo weakness, not proof of our sentence-level failure cause. Measure token fragmentation and controlled corruptions on fitting/development cases before replacing the tokenizer. A typo fixer may alter negations, names, amounts or valid short words.

### 12. RoLASER, LREC-COLING 2024

[Paper](https://arxiv.org/abs/2403.17220). Teacher–student sentence training aligns noisy user-generated text to clean representations. Its reported robustness improvements concern LASER and its own UGC measures; they are not multipliers for Yus accuracy. The transferable hypothesis is clean/noisy fitting-pair consistency, with one encoder at deployment. Training takes additional work, and invariance must not erase label-changing edits. Keep our inspected typo pattern out of confirmation design.

### 13. Conformal Intent Classification and Clarification, NAACL Findings 2024

[Paper](https://aclanthology.org/2024.findings-naacl.156/). Converts uncertainty into intent sets and targeted clarification, with evaluation across seven datasets. Its marginal coverage guarantee requires its statistical assumptions; it does not guarantee OOS rejection, classwise coverage or robustness to arbitrary shift. This could support an honest “A or B?” product response rather than forcing a label, but changes the API/task and does not improve one-shot accuracy by itself.

### 14. Differentiable Product Quantization, ICML 2020

[Paper](https://arxiv.org/abs/1908.09756). Learns shared codebooks for token embedding subvectors and discrete token codes. Its experiments report 14–238× embedding compression across ten datasets, not that reduction for whole encoders or guaranteed MiniLM quality. Its BERT experiment changes embeddings during both pretraining and fine-tuning, so it does not establish success for cheap posthoc MiniLM substitution. Actual runtime depends on lookup/reconstruction support, and all integer codes must count toward storage.

### 15. Aggregate Semantic Grouping, EMNLP Findings 2025

[Paper](https://aclanthology.org/2025.findings-emnlp.1319/). Uses product-quantized token components, concatenated into the normal-width embedding before the transformer. The headline 0.4–0.5% embedding parameters and >95% relative task performance do not imply 95% accuracy or total-model/storage retention. Table 2 includes a zero-shot WikiANN result 25.84 versus 50.75 for its mT5 baseline, a substantial regression. The codebook idea warrants a controlled test, not adoption of its strongest abstract claim.

Primary source snapshots and SHA256 hashes are in [the source manifest](yus-deep-research-v2-sources.json). PDFs stay local. External results above are not Yus runs and are not ranked as comparable benchmarks.

## The training change I would prioritize

Current: h=encoder(x); train CE(h)+.1SupCon(normalize(h)). Proposed controlled alternative: CE(h)+.1SupCon(normalize(g(h))). Use a fixed 384→384→128 ReLU projector: 197,120 training-only parameters, no BatchNorm or new dropout. Remove g for deployment; keep the same raw 384-dimensional logistic probe and normalized-h detector as controls. This adds zero deployed parameters if exported correctly, but training compute and capacity do increase. It does not make the existing 22.7M encoder smaller.

Use a four-arm matched comparison: direct SupCon, projected SupCon, direct hybrid and projected hybrid, with paired batches/seeds and equal exposure. This permits examining whether the projector benefit differs between objectives; the three-arm subset without direct SupCon cannot identify that interaction. Fix projector LR and architecture before scores; initialize it with a separate RNG stream and reset dropout seeds. Record encoder/projector/total gradient norms and clipping, because a projector can change global clipping. Gradient-angle measurements may explain a result but cannot prove a causal mechanism alone. No training was launched in this research pass.

## A less obvious DCL constraint

With exactly one positive and 30 negatives per anchor, let a=positive similarity/temperature and N=sum(exp(negative similarity/temperature)). Then:

- Ordinary contrastive loss: −a+log(exp(a)+N).
- DCL: −a+log(N).
- Ordinary loss=softplus(DCL), and its gradient=q×DCL gradient, where q=N/(exp(a)+N).

This holds for each anchor through all differentiable features, not just the anchor vector. Batch gradients differ because q varies across anchors. CE mixing, AdamW and clipping further prevent equivalence to one global learning-rate change. DCL's numerical loss can be negative; compare outcomes and gradients rather than loss magnitudes.

A float64 autograd check verifies both this identity and the equivalence of DCL to ordinary per-anchor losses divided by detached q; maximum numerical errors are below1e-15. [Check](dcl-one-positive-gradient-check.json), [reproducer](../scripts/check_dcl_one_positive.py). Without detaching q, it is a different objective.

On cached final fitting features, 100 balanced evaluation-mode batches per model give median q ≈ .078–.087 for hybrid and .015–.016 for SupCon. This indicates potentially large reweighting, but is only a final-checkpoint/no-dropout proxy, not a trace of training dynamics. Keep this as a second training experiment, with effective CE/contrastive gradient strength monitored. Do not bundle it into the first projector test.

## A separate size-focused lead: codebooks while preserving transformer depth

Yus's word table has 30,522×384=11,720,448 floats, 51.6% of the encoder's parameters. Our earlier compressed recipes lost accuracy. Their low-rank restriction and a product-codebook representation are different: choosing a short component in each subspace does not force every reconstructed word vector into one global rank 64 subspace. This distinction makes codebooks worth investigating; it does not predict a quality gain.

A concrete storage calculation, not a model experiment: split 384 into 32 chunks of 12 values; learn 256 codewords per chunk. Float32 codebooks require 256×384×4=393,216 bytes. A 30,522×32 uint8 lookup map requires 976,704 bytes. Total 1,369,920 bytes versus 46,881,792 for the dense word table. Keep all six transformer layers in float32: encoder parameter-state storage becomes approximately 45.34 MB rather than 90.85 MB, excluding classifier/tokenizer/metadata/allocator/runtime. Integer mappings are real storage even when absent from a trainable-parameter count.

This could roughly halve weight-state bytes while preserving transformer depth; it cannot be called faster or equally accurate yet. Reconstruct only requested token rows. Decoding the entire dense table at startup would forfeit the intended resident-memory saving. In the encoder-only design the components are concatenated before attention, so they need not expand the transformer's token sequence. Gather kernels, graph compilation, padding and codebook precision still need measurement on this Mac.

First isolate embedding reconstruction on a frozen checkpoint, compare vector/logit perturbations on fitting/selection data, then test controlled fitting-only repair if needed. Compare against an 8-bit embedding-table control with identical transformer layers: approximately 55.69 MB encoder bytes before scales, versus the PQ estimate 45.34 MB. The additional saving must justify codebook complexity and any quality loss. Keep rare wordpieces and the tokenizer inventory; silently pruning unfamiliar tokens would change task coverage. Do not combine codebook changes with layer removal, a new gate and new contrastive training in the same attribution claim. This remains a research proposal; the prior decision to defer model compression experiments is unchanged.

## Experiment order and stop rules

1. **Cached-score study:** hold classification fixed; compare current familiarity, raw margin, MSP and one centered-pNorm control. Fit/calibrate on development only; measure both supported-error ranking and OOS rejection where labeled OOS exists. Report risk–coverage curves, correctly accepted fraction and threshold-sampling sensitivity. No “winner” from the inspected HWU test is confirmatory.
2. **One-backbone geometry:** compare a fitting-only shared-shrinkage Mahalanobis/prototype detector or fixed intermediate-layer detector to the selected cheap control. A prototype/whitening representation can reduce detector storage; it can also miss multimodal classes. Avoid per-class 95% thresholds with only 549 calibration rows and one missing class.
3. **Projected hybrid:** the training ablation above, separately from detector selection. If it fails accuracy/useful-coverage/OOS gates, retain the negative result rather than combining more tricks.
4. **Clean/noisy consistency:** a separate fitting-only robustness ablation using multiple edit families and a held-out corruption family. Preserve label-sensitive text, keep clean controls and measure natural noise separately. DCL or local-neighborhood training comes after the simpler controls, not in one unidentifiable mixture.

For the cheapest margin gate there are no additional learned parameters or encoder passes; it uses already computed class scores. Replacing an 8954×384 float32 HWU reference bank (13.75 MB) with 64 centroids plus a 384×384 float32 whitening matrix is about 0.69 MB of detector arrays before metadata. These are arithmetic estimates, not measured process-RAM or end-to-end latency savings, and the detectors may behave differently. Keeping the original bank for fusion would retain that storage cost.

A confirmation study must reserve new task/request outcomes before fitting and detector selection. Existing BANKING/CLINC/HWU/OOS cohorts are inspected; changing their thresholds is diagnostic. Use the same detector selection budget, group disjointness, separate calibration, all paired seeds and numeric replay. Require useful-answer gains alongside OOS controls and measured batch-one runtime. A single dataset can support a scoped result, not a claim to beat general decision models.

The actionable bet is **a better separation of correctness and support with one deployed encoder**, plus training-only geometry changes if the cheap controls justify them. No new architecture novelty, faster runtime, smaller checkpoint or new accuracy gain is claimed by this research pass.
