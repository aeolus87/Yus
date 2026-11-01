# After the pair failure: diagnose the task, qualify a teacher, preserve the small serving model

Research decision, 1 November 2026. Parent result: `2370887`. This round reads existing results/code and primary literature only. No new fitting, scoring, feature generation, case adjudication, model change or protected-final access.

## What we can say about the failure

The experiment failed its declared practical screen. The linear head has some ranking information beyond the similarity-only control, but different-root acceptance remains 94.521% at 94.510% same-root acceptance, equal-label means. That is inadequate on this particular mined-pair task. It does not change Yus's request accuracy or measure unsupported-request rejection.

Several explanations remain live, with different levels of evidence:

1. **The sampler creates a shortcut. Observed.** Positives are hash-selected within root, while negatives maximize cosine over other-root references. All affine controls learn negative slopes. A rule that reverses resemblance therefore helps this deliberately selected distribution, yet damages labels where resemblance was useful. The added control prevents claiming this reversal as a semantic breakthrough. Beating it does not remove every sampling artifact.
2. **Averages hide incompatible category behavior. Observed.** Alarm and snooze pair rankings collapse, including under the affine control. Overall fold direction is favorable because other labels offset them. A pooled 95% positive calibration rule also does not protect every category's retention. This is evidence of uneven transfer, not proof that one specific word or layer causes it.
3. **The tiny head is a restricted readout. Established from code; its causal importance is untested.** Its logit is `b + sum(a_j*abs(u_j-v_j)) + sum(c_j*u_j*v_j)`. It can weight coordinatewise differences and diagonal products. It cannot inspect tokens or directly learn cross-coordinate products. A relevant distinction could be absent from these features, accessible to a different readout, or merely poorly fitted here. This experiment cannot distinguish those possibilities.
4. **Regularization and training targets may be mismatched. Plausible, unmeasured.** One C1/no-scaling fit with roughly 1,000 correlated pair rows and 768 features is not a capacity test. Product and difference coordinates need not have comparable scales. Fitting weights anchors by their counts; the reported target weights roots equally. Convergence proves the solver stopped, not that representation capacity is exhausted or that underfitting/overfitting is diagnosed. No retrospective C/feature search is warranted under the closed protocol.
5. **We trained root agreement, not executable capability support. Established scope limitation.** Same root can cover different arguments; different roots can overlap an authored capability description. The prior context/ambiguity audit is not a measured label-noise rate for these fitting pairs. Symmetric same-root matching is also not directional request-to-capability entailment. A larger model cannot supply omitted user context with certainty.

The strongest conclusion is therefore: **this fixed linear recipe is insufficient; “MiniLM has lost action information” remains unproved.** Keep the previous input/pooling clue separate too. Prefix positions dominate the arithmetic mean for short requests, but contextual token states and calibrated score geometry prevent inferring semantic influence from token counts. No pooling ablation was performed.

## What the literature changes

The [researcher report](YUS_POST_PAIR_RESEARCH.md) and [independent challenge](YUS_POST_PAIR_CHALLENGE.md) keep source settings and limitations explicit. The useful leads are:

- **A teacher used only during training.** [Augmented SBERT](https://aclanthology.org/2021.naacl-main.28/) supports transferring joint-pair supervision to an independently encoded student; pair selection matters. This offers a plausible path to better learned representations without serving a second encoder.
- **Teach relative distinctions, while retaining the original classification task.** [Margin-MSE](https://arxiv.org/abs/2010.02666) and [Menon et al.](https://proceedings.mlr.press/v162/menon22a.html) motivate training against teacher rankings. Retrieval gains are not intent/OOD forecasts. Relative margins remove a shared additive score offset, **not arbitrary scale**; bounded cosine student margins and unbounded teacher logits need a prospectively defined fit-only scale or alternative bounded target. Better ranking alone does not establish absolute support calibration.
- **Directly train semantic contrasts, with regression checks.** The [Intent Semantics Toolkit study](https://aclanthology.org/2024.acl-long.33.pdf), Table 3, improves instructor-large original hard-triplet success 23.4→51.1 and original10-shot classification 86.2→87.2, while implicature binary classification 73.9→73.6. It does not use our MiniLM recipe or establish no-regression routing.
- **Specialized semantic training can damage general behavior.** [Negation/hedging research](https://arxiv.org/html/2507.12782v1) makes this tradeoff visible. An action-focused objective needs preservation checks, not just a more impressive contrast benchmark.
- **Training-only negative guidance is another component, not a free add-on.** [GISTEmbed](https://arxiv.org/abs/2402.16829) is relevant to filtering unreliable negatives. A guide's notion of similarity may disagree with operational intent boundaries, so filtering cannot replace label validation.

These sources support a research direction, not a novel-method or competitive-ranking claim. The direct intent evidence [DNNC](https://aclanthology.org/2020.emnlp-main.411/) supports trained joint comparison but includes more serving work when deployed; it does not validate our former frozen-vector shortcut.

## What to try, in priority order

**First: qualify one joint-text teacher offline.** This is the next bounded proposal endorsed by both reviews. It asks whether a specified model, allowed to read both sentences together, supplies reliable supervision on our intended task. It is not another student run or a deployed reranker.

Before any execution, select and pin one checkpoint, revision, license, input convention, score semantics and any fitting-only adaptation budget. A generic semantic-similarity score or one-way NLI score is not automatically a same-root/action score. The model must earn its role as a teacher. No menu of models or substitute checkpoints after failure.

Use fitting-partition-only label-disjoint endpoints; retain the existing probe as historical diagnostic evidence. Freeze separately reported random-negative and hard-negative strata, including appropriate same-root positives, before teacher scores. Select examples independently of teacher outcomes. Maintain root labels as the primary declared task; separately inspect a blinded, fixed subset for operational meaning and ambiguity, with AI review explicitly provisional. Human-validated capabilities would be needed before real-world capability claims. Do not delete disagreement cases after outcomes.

Compare teacher and fixed controls on identical pairs, with positive-only calibration and per-category retention/rejection. Require a substantial practical advantage and predeclared protections against category collapses. Numerical gates and power limitations belong in the future frozen brief, not a post-result decision. Shared references, overlapping fold training and already inspected fitting categories still limit confirmation. If the one teacher fails, stop this teacher proposal; it does not disprove all token-interaction models.

**Only if qualification succeeds: a separately frozen same-size student experiment.** Compare ordinary supported-label encoder adaptation with the same adaptation plus teacher supervision, matched initialization, exposure, seeds, labels and model-selection budget. Keep the six-layer 384-wide MiniLM, tokenizer/input budget and serving head/reference policy fixed. Preserve the supervised label objective; measure whether teacher supervision adds value beyond simply training the encoder again. Discard the teacher and all temporary training modules before export. Do not simultaneously compress layers, alter pooling, add a verifier or change rejection formulas.

This differs from earlier failed experiments: compression v1 distilled class probabilities/pooled features into smaller students, and token matching v1 trained MaxSim-based similarity. Neither establishes that validated joint-pair teacher supervision will work for an unchanged six-layer student. Their failures remain evidence against assuming easy transfer, not reasons to rename an old recipe as a discovery.

**Lower-priority hypotheses:** a clean content-pooling ablation or training-only semantic auxiliary supervision could preserve deployed parameter shapes. Their current evidence is weaker or addresses a different mechanism. They should not be bundled into the teacher experiment or run as silent fallback arms. Changing only thresholds cannot create new ranking information; reopening C/MLP search on the closed probe would not establish a better request system.

## Small and fast: explicit resource contract

The intended student still has the same 22,713,216 encoder parameters. The current 18-root linear head adds 6,930, for 22,720,146 parameters in that specialist configuration. A future exact serving graph could keep those shapes and one encoder forward; the teacher would exist only in offline preparation/training. This is a design constraint, **not a demonstrated accuracy improvement, smaller model or latency guarantee**. Reference storage, token lengths, calibration and runtime overhead still count. Training/teacher costs must be reported separately from serving.

For any later request-level evaluation, report forced-choice accuracy, correct accepted requests, accepted supported mistakes, per-intent unknown acceptance and positive retention, parameter/artifact bytes, peak memory and full-handler median/tail latency. A pair-task pass is insufficient. Keep protected final labels and official test unopened until one consequential request-level protocol is chosen and sealed. More research cannot promise universal absence of tradeoffs; adoption can require that every prospectively stated quality/resource condition is met.

## Current decision

Research only. Keep the failed pair recipe closed and Yus unchanged. The strongest next proposal is **one teacher-utility qualification study**, followed by same-architecture student learning only if that prerequisite succeeds. No training, model scoring, additional semantic review or final access was performed in this research round.
