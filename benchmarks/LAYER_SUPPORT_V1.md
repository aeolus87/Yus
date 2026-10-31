# Layer support v1: early layers do not improve the joint development criterion

Neither block1 nor block3 qualifies. The frozen rule retains block6; no new detector, encoder training, compression or default change follows. **Official test and all ten final-unknown root labels remain unencoded and unscored.**

This is a new MTOP root-intent development transfer task. Its numbers are not a regression measurement against our old Bitext/BANK/CLINC models, not final confirmation, and not a competitive ranking.

## Primary result

Original pinned frozen MiniLM, same fitting-only block6 classifier for all three cosine gates:

- Block1: supported correct-and-accepted **88.804%**, unknown-intent macro false acceptance **95.016%**.
- Block3: supported correct-and-accepted **88.499%**, unknown-intent macro false acceptance **92.300%**.
- Block6: supported correct-and-accepted **88.244%**, unknown-intent macro false acceptance **90.000%**.

![Primary development results](results/layer-support-v1-results.png)

Macro unknown acceptance weights each of the ten unknown intents equally. Request-weighted unknown acceptance is **94.340% / 91.156% / 88.208%** for blocks1/3/6. The layers share exactly the same **92.366%** supported forced-choice accuracy because the classifier and its block6 inputs are identical.

Relative to block6, block1 useful gain is **+.560 percentage points**, conditional paired95% interval **[−.509,+1.578]**; block3 **+.254**, interval **[−.814,+1.323]**. These small supported gains accompany worse unknown acceptance.

Request-weighted unknown acceptance increases **+6.132points**, interval **[+4.124,+8.137]**, for block1 and **+2.948points**, interval **[+.825,+4.953]**, for block3. Macro-intent increases are **+5.016** and **+2.300points**; intent-cluster intervals **[−1.079,+13.807]** and **[−1.941,+9.342]** are wider and include zero. This distinction limits generalization across unknown categories despite the positive case-conditional intervals.

The three development-unknown groups have4/3/3root labels. Their block6 macro acceptance is **80.750% / 92.333% / 100.000%**; block1 **93.603% / 93.000% / 98.915%**; block3 **87.603% / 92.333% / 98.529%**. Neither early layer reaches the required overall2-point OOD reduction. `eligible_early_layers:[]`, `selected_primary_layer:6`.

## Secondary transfer checkpoints

All three existing Bitext projected-hybrid encoders were fixed in advance. Each gets a new fitting-only task probe, with no encoder updates. None selects the primary layer or rescues failure:

- Seed87 macro unknown acceptance blocks1/3/6: **94.416% / 93.269% / 81.505%**.
- Seed137: **94.516% / 92.169% / 79.029%**.
- Seed2026: **94.416% / 92.410% / 82.378%**.

Their supported forced-choice accuracies are **93.028% / 93.333% / 93.435%**. Better absolute block6 transfer numbers do not authorize choosing a seed or replacing the primary encoder after the fact. Every secondary checkpoint has worse early-layer macro OOD acceptance than its own block6. All twelve layer/encoder paths, supported coverage/mistakes, per-intent values and conditional effects are preserved in the [summary](results/layer-support-v1-summary.json) and [source-bound decisions](results/layer-support-v1/).

## Source, withholding and exposure

[MTOP official release](https://ai.meta.com/blog/democratizing-conversational-ai-systems-through-new-data-sets-and-research/), [official archive](https://dl.fbaipublicfiles.com/mtop/mtop.zip), SHA256 `0c086500aed2ed48d3df383c91664b152e4a46e2adef6a635fa16d508ebaec0b`. Archive license **CC BY-SA4.0**. We convert the author-defined top-level intent column into a classification label and use only the raw utterance plus a neutral instruction as input. This is not full semantic parsing or deployed-user traffic.

Official train+eval form a development pool; officialtest is reserved. Uniform historical exact exclusions, conflicting-root quarantine, canonical duplicate collapse and officialtest-priority exclusion are applied before allocation. The retained reserve has **4,357canonical officialtest requests**; a further **2,361development-pool requests** have final-unknown root labels and remain unused. Reserve hashes are recorded, not model outcomes.

Thirty-eight eligible root labels (>=60canonical pool requests each) are assigned by one frozen hash ordering: **18known,10development-unknown,10final-unknown**. Development unknowns split into three groups. Ineligible root labels remain unused. No labels or salts were repaired after preflight.

Known requests containing any withheld root label anywhere in their parse are excluded (**719rows**). Development-unknown requests containing final-unknown or other development-group intents are excluded (**7rows**). Annotation metadata never enters the encoder. Duplicate-text parse intents are conservatively unioned before these checks.

Known source groups use fixed60/20/20fitting/calibration/development-ID allocations; fitting cap100canonical groups per intent. Unknown cap100per intent, same fixed text-hash order. Actual **1,539fitting / 1,940calibration / 1,965development-ID / 848development-OOD**. Canonical groups are disjoint and no development text overlaps reserved officialtest. Historical exclusions establish exact-string separation, not absence of semantic near duplicates or public-pretraining exposure.

Original MiniLM is the primary encoder, pinned revision `1110a243fdf4706b3f48f1d95db1a4f5529b4d41`. Secondary encoders have prior Bitext supervised exposure. We can establish withholding from these task probes and detector selection, not that the underlying concepts were never encountered in pretraining or other tasks.

## Frozen implementation and calibration

Data/code/protocol committed **dfaeda4** before feature extraction. Feature/head/calibration seals committed **8944c89** before development gate outcomes. Exactly blocks1/3/6, using transformer hidden-state indices after those blocks, attention-mask mean pooling including instruction/special tokens, same max256tokens and batch64. No layer0, layer fusion, alternate score, whitening or earlier-layer classifier.

All four encoders run in inference mode, with no optimizer updates. One fitting-only raw-block6 LogisticRegression(C=1,max_iter=5000) per encoder; convergence iterations **74/57/59/49**. No head tuning or seed selection. Every layer gate uses identical block6 classifications for its encoder and max cosine to the same fitting requests, represented at that layer.

Separate pooled calibration lower5% quantiles (`method=lower`), accept>=threshold. Every gate accepts **1,844/1,940** calibration requests. All permitted requests are below256tokens; maximum47including the fixed instruction. No reserved request is tokenized or encoded.

The selection rule uses original MiniLM only: useful>=block6; block6-minus-early macro-OOD reduction>=.02as a point estimate; at least two of three groups improve; no group worsens by>.01. Rank qualifying early layers by smallest macro acceptance, ties favorblock3. Otherwise retainblock6. The code selectsblock6 as specified.

## Sensitivity and audit

Two thousand paired class-stratified case-bootstrap draws seed20261115; one canonical request per row. Two thousand paired intent-cluster draws seed20261117. Intervals are conditional development diagnostics, not independent confirmation or post-selection guarantees.

One thousand paired calibration-row resamples seed20261116 keep representations, probes and development requests fixed. Original-encoder useful effect2.5/50/97.5percentiles:

- Block1: **[−.408,+.560,+1.679]points**; macro-OOD effect **[+3.216,+4.616,+6.316]points**.
- Block3: **[−.662,+.305,+1.477]points**; macro-OOD effect **[+.304,+2.447,+4.694]points**.

These threshold-sampling sensitivity ranges do not refit heads or encoders and are not new population intervals. Both earlier layers retain an OOD increase under this check.

**52software tests passed** before freezing. Independent verifier reconstructed exact data allocation from the official source and historical exclusions, including first parsed root, duplicate metadata unions and nested leakage guards. Before outcomes it verified all four feature/record hashes, exact fixed-C head refits, convergence, every calibration score/quantile/acceptance count. Separate tokenizer→backbone→manual pooling on six fitting/calibration requests per encoder matches cached blocks1/3/6 within **4.77e−7**.

After outcomes the verifier independently replayed all twelve score paths, source-bound predictions, unchanged classifications, gates, metrics, case/intent intervals, calibration sensitivities and primary selection. No mismatch was found. Only the expected **24development/calibration NPZ caches** exist, with no reserved feature files. Researcher interpretation was independent. Roles share this host/filesystem and have separate conversational contexts; no independent retraining. [Reviews](layer-support-v1-independent-reviews.json).

## Decision and limits

Earlier contextual features do not improve this specific cosine gate at this operating rule. This does not prove block6 destroys or preserves particular information, nor that all intermediate representations are useless. Geometry, pooling and normalization affect which information the score can access.

The stronger practical warning is that **even the block6 primary gate admits90% of unknown intents on average**. General assistant-language familiarity is insufficient evidence of membership in a particular supported label inventory. That interpretation is consistent with these results; the underlying mechanism was not identified.

No compression run is justified by this result. Earlier-layer detection would still require block6for classification, with added activation/reference storage; no early exit, parameter reduction, latency improvement or measured serving equivalence is claimed.

Close the declared development experiment. Keep officialtest and final-unknown groups untouched. Any further residual/classifier-conditioned diagnostic requires a separate protocol on development data, and any final performance claim requires frozen choices before reserved scoring. Do not tune more pooling/thresholds under this experiment name.

[Brief](LAYER_SUPPORT_V1_BRIEF.md), [manifest](layer-support-v1-data-manifest.json), [code/input freeze](models/layer-support-v1-freeze.json), [feature seal](models/layer-support-v1-features-freeze.json), [head/calibration seal](models/layer-support-v1-head-calibration-freeze.json), [implementation](../src/yus/layer_support.py), [plot reproducer](../scripts/plot_layer_support_v1.py).

Reproduction requires the pinned local source and historical caches with clean output directories. Stages are `python -m yus.layer_support prepare`, `freeze`, `features`, `fit`, then independent head/calibration audit before `evaluate`. Do not overwrite/refreeze the closed experiment to legitimize altered settings. Raw source text, feature/logit arrays and local model caches are not pushed.
