# Yus research v3: support geometry before more encoder training

Research date: 2026-11-01. Research and algebra only. No new model training, detector fitting, request scoring or accuracy result. Existing researcher and verifier worked independently with separate conversational contexts, read-only, on the shared host/filesystem. They are not separate machines.

## Decision

The strongest next experiment is **one fixed, class-conditioned, normalized shared-shrinkage distance detector against current nearest-reference cosine**, holding the trained classifier fixed. The independent researcher and verifier both favored this family. Relative distance, mixtures, residual fusion and depth distillation remain separate hypotheses, not extra settings to search after a result. Ordinary MD's published fine-tuned result does not establish superiority of our proposed normalization, predicted-class conditioning and shrinkage adaptation.

Latest evidence: projected hybrid increased correct-and-accepted requests by .635 percentage points on the synthetic Bitext task, but unknown acceptance increased by 1.432 points and failed the prespecified noninferiority gate. Margin-only rejection previously failed much more severely. These establish a practical classification/rejection mismatch; they do not establish anisotropy, multimodality or any particular cause. See [projector results](../benchmarks/PROJECTOR_V1.md) and [gate results](../benchmarks/GATE_DIAGNOSTIC_V1.md).

Current cosine is **not one ball around one class center**. It takes the best cosine over fitting examples: geometrically, a union of equal-angle caps around many references. The proposed change tests the shape and class conditioning of support, not simply replacing a single sphere with many regions. A possible diagnostic confound is whether an unknown request is supported by some known example that belongs to a different class from the classifier's answer.

## Primary evidence examined

### Ellipsoid boundaries: direct intent evidence

[EliDecide, AAAI 2026](https://ojs.aaai.org/index.php/AAAI/article/view/40837), [versioned full text](https://arxiv.org/html/2511.16685v1), learns class boundaries `||A_c(h-mu_c)|| <= radius_c`, alongside contrastive BERT representations and pseudo-open samples. Published Table 1 reports BANKING average open-set F1 82.76 versus ADB 79.97 across three known-class proportions. These are open-set metrics, not our closed-set accuracy. The full method changes more than geometry. An unconstrained `A` gives positive-semidefinite `A.T A`; strict positivity/boundedness requires full rank. A frozen MiniLM covariance detector would be our adaptation, not a reproduction.

### Multiple regions: direct intent evidence, defer complexity

[MOGB, AAAI 2025/preprint](https://arxiv.org/html/2412.13542v1), alternates granular-ball clustering with representation learning, then uses multiple centers/radii. At 75% known BANKING classes it reports open-set accuracy 82.69 versus ADB 81.08. Different label partitions and representation training prevent direct comparison with Yus. Two fixed prototypes per class are not this full method. Small clusters make radii unstable; unions may admit more unknowns. More expressive boundaries should follow, rather than accompany, the first controlled geometry test.

### Relative Mahalanobis: important positive AND negative result

[Ren et al., 2021](https://arxiv.org/html/2106.09022), subtracts background distance from class distance. CLINC OOD AUROC improves 75.48 to 91.98 on pretrained BERT features, but **after fine-tuning ordinary MD scores 97.92 versus RMD 97.62**. Thus the impressive pretrained gain does not justify prioritizing RMD for already fine-tuned Yus. A background correction remains a later hypothesis. Its reported AUROC does not establish useful-answer coverage at our operating threshold.

### Normalization and covariance: useful but mostly vision evidence

[Mahalanobis++, 2025](https://arxiv.org/html/2505.18032v1), studies L2 normalization before Gaussian fitting across 44 vision models. Feature magnitude can distort ordinary distance. It motivates a fixed normalization choice, not a text gain guarantee. [Kamoi and Kobayashi, 2020](https://arxiv.org/abs/2003.00402), finds that detection can exploit information not useful to classification. That challenges any assumption that detection must exclusively use classifier-discriminative directions.

### CORE: inexpensive, with claims requiring care

[CORE, March 2026 preprint](https://arxiv.org/html/2603.18290v1), combines energy with predicted-class residual-prototype cosine. Its residual removes only the predicted weight direction; it is not the full classifier nullspace. Vision-only results and explicitly reported near-semantic OOD limitations weaken transfer to our hardest cases. Orthogonality alone does not establish independence; adding standardized scores is not a logical OR, since one high score can compensate for a low one. Keep as a separate cheap research lead, not the first candidate.

### Depth training: separate route to real speed

[2D Matryoshka Sentence Embeddings, 2024](https://arxiv.org/html/2402.14776v3), trains embeddings usable at different layers and widths. Merely shortening the final embedding still traverses the encoder; reducing depth addresses encoder work. It offers an established alternative to deleting layers from an unprepared model, but does not establish Yus accuracy or OOD retention.

[MIPIC, ACL Findings 2026](https://aclanthology.org/2026.findings-acl.676/), [full paper](https://aclanthology.org/2026.findings-acl.676.pdf), aligns token relations across widths and progressively transfers deeper semantics into earlier layers. It studies small encoders including TinyBERT-6L. The authors explicitly identify extra training costs and checkpoint/hyperparameter dependence. Dimensional compression results should not be called reductions in whole-model parameters or latency. Its BANKING evaluations do not validate Yus unknown rejection. Investigate after the support detector, with separate controls for ordinary distillation and equal training exposure.

## Candidate definition, not a frozen protocol

Let `h` be the existing 384-dimensional feature and `u=h/max(||h||,epsilon)`. Compute class means from fitting rows only. Pool within-class residuals to estimate a shared covariance. Use a specified automatic Ledoit-Wolf shrinkage estimator rather than a manually searched strength:

`Sigma_lambda = (1-lambda) Sigma_within + lambda trace(Sigma_within)/384 I`.

Use the unchanged classifier's predicted class `c_hat`, not the gold label:

`s(u) = -(u-mu_c_hat).T inverse(Sigma_lambda) (u-mu_c_hat)`.

Higher means more supported. Use a stable factorization/solve; verify numerical conditioning and finite scores. The original raw-h classifier remains unchanged. One shared dense float32 precision plus 20 class means needs **620,544 bytes**, excluding estimator/factorization scratch, metadata and any retained redundant tensors. A 11,861-row float32 reference bank needs **18,218,496 bytes**. These are storage arithmetic, not measured RSS or speedups. A full transform costs O(d^2), so actual batch-one serving timing remains necessary.

This changes both conditioning and shape relative to current cosine; any favorable result would not identify which caused it. If mechanism identification becomes necessary, a separately declared predicted-class cosine control can isolate conditioning. Do not add that control after seeing the candidate outcome.

An alternative later RMD score is `d_background(u) - min_c d_class_c(u)`, with both covariances fit only on fitting rows. It is distinct from predicted-class support. Shared covariance still allows different class centers, but does not learn different orientations for every class. One ellipsoid can bridge holes between true modes; normalization can discard useful magnitude; shrinkage can suppress useful small-variance directions. No distributional model is guaranteed correct.

Calibrate a pooled threshold on separate ID calibration rows using the same prespecified retention rule for both detectors. Do not fit means/covariances or pick candidate settings on calibration. Do not use classwise thresholds yet: Bitext has about 103 calibration rows per known class on average, only around five observations in a nominal 5% tail. HWU calibration is thinner and misses a class.

Existing test requests and unknown labels are inspected. A bounded cached-feature comparison can only be a **retrospective diagnostic**. Confirmation requires a genuinely reserved source/label protocol with separate geometry fitting, selection, calibration and final ID/OOD evidence, plus disclosure of historical encoder/task exposure. Reassigning already-scored unknown labels or deleting difficult labels does not create a fresh test. Track correct-and-accepted fraction, accepted mistakes, OOD false acceptance, per-unknown-intent effects, calibration sensitivity, storage and handler latency. Keep all seeds; no secondary winner promotion. A frozen classifier cannot improve its forced-choice accuracy through a new rejection gate.

## A precise residual insight, checked locally

For classifier matrix `W` with 20 rows and 384 columns, subtract the mean row: `Wc=W-mean_rows(W)`. Adding a common row to every classifier weight preserves softmax probabilities and relative logits, so using `Wc` avoids dependence on that equivalent parameterization. A vector `delta` in `null(Wc)` changes all logits equally and therefore leaves preferences unchanged, including with the fixed existing bias.

`rank(Wc)<=19`, so at least **365 feature dimensions** can leave relative logits unchanged. On the existing direct-hybrid seed-87 head, float64 SVD finds rank 19. A constructed unit null direction changes relative logits by at most **4.68e-16**. This is algebra about the deployed head, not evidence that those dimensions encode unknownness or that real request embeddings can move freely along them. A residual detector could still mostly detect writing style and fail adjacent intents.

The [checker](../scripts/check_support_geometry_v3.py) also demonstrates: a residual orthogonal to one class weight changes another class logit; two orthogonal coordinate directions can carry perfectly correlated random variables; and a summed score can accept despite one very low component. For that last example higher scores mean support, each component rejects below zero, and the sum rejects below zero: components -10 and +12 trigger an OR of component rejections, but their +2 sum accepts. Its [output](support-geometry-v3-check.json) contains arithmetic only. No encoder was run and no request-level outcomes were examined in this pass.

## Research conclusion

Priority order is a research judgment, not a published performance ranking: (1) fixed normalized shared-shrinkage predicted-class support; (2) residual or relative-distance diagnostic if the first result warrants it; (3) multimodal boundaries with enough independent examples; (4) depth-aware distillation as a separate speed study. No novelty claim, promotion, new benchmark result or competitive rank follows from this research.
