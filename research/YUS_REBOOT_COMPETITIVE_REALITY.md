# Competitive reality and the next model experiment

Independent competitive/method audit, 1 November 2026. Primary papers, maintainer repositories, official model cards and public metadata only. No inference, training, paid API, model-weight download or frozen-artifact modification was performed. Repository/source metadata fetches are not local benchmark runs. Current Yus runtime results remain 69/80 forced choices and 13/80 correctly accepted; this note does not change them.

## Main conclusion

The credible next route is **task-aligned, candidate-conditioned learning with an explicit learned no-match outcome**, not another wrapper, cosine cutoff or claim that the smallest backbone is automatically adequate. A compact joint reader is plausible; beating Laya or Jev is **not established**. The decision-library competitors have actually trained models to interpret state/questions/options together, whereas our runtime prototype repurposes independently encoded semantic similarity without decision training.

After independent research and agent discussion, I recommend one bounded **task-aligned tiny NLI qualification**, described below, before any custom training. It is a proposed experiment, not a new capability or a promised win. A custom 17M candidate-conditioned reader remains a conditional future hypothesis; starting it immediately would require another unqualified data/recipe choice and risks repeating the teacher loop.

## What the competitors actually establish

### Laya: the strongest direct open architectural reference, with substantial limits

The official model card describes ModernBERT-large plus two decision-head transformer layers and option-mask scoring, about 421M parameters for English. Runtime options are represented inside the decision computation rather than matched against a cached general embedding. Maintainer code is Apache-2.0. Crucially, the current README says base checkpoints score about .362/.352 on typed-decisions versus .318 random and .461 majority; .766 comes from specialization on that benchmark's training split. Those are different conditions. Its reported T4 timings are not M4 measurements, and its cross-vendor comparisons are not byte-identical local Jev tests. [Official card](https://huggingface.co/convaiinnovations/laya), [pinned maintainer README](https://github.com/NandhaKishorM/laya/blob/03179e818f5922a3a2d9b5b14d418e3977cd2451/README.md).

**Inference:** Laya supports studying typed, candidate-conditioned supervision. It does not establish that we need 421M parameters, that 17M is sufficient, or that proper-scoring-rule training guarantees calibration on a new commerce workflow. The owner's own weak zero-shot disclosure is a reason to test transfer rather than copy promotional claims.

### Jev: the actual proprietary model cannot be reconstructed from the TypeScript client

TypeSafe's official documentation defines state plus typed `choice`, `score` and `noul` questions, evaluated independently; its primer names RLCD as its training approach. These are product/interface claims, not an open checkpoint or full reproducible training specification. The TypeScript/Python client is not the neural model. This research neither called the API nor obtained an official parameter count. Claims that Yus is already lighter or more accurate than Jev would be unsupported. [Official introduction](https://docs.typesafe.ai/introduction), [official training primer](https://docs.typesafe.ai/introduction/machine-learning-primer).

### Kev: real decision training, but small does not imply broad transfer

Kev's open card describes LoRA plus a pointer head on Qwen3.5-0.8B, used prefill-only rather than autoregressive answer generation. The 0.8B card reports .586 over fourteen held-out public datasets and .515 over held-out development task families. These are not our pack, hardware or a competitor ranking. Code is Apache-2.0; the checkpoint card, base-model and adapter terms must all be retained. This is considerably larger than Yus, and its transfer results warn against assuming that architecture alone solves new tasks. [Pinned card](https://github.com/jaredpalmer/kev/blob/2074cc44256200bb37540103fa4572901faa10f3/docs/model-cards/kev-0.8b.md).

### NanoJev: useful complete-set supervision and interaction reference, not a text-router accuracy result

The maintainer describes a Qwen3-0.6B backbone, shared dynamic-candidate heads, set attention for choice and complete-question cross entropy. Its strong demonstrations come from supervised game questions and simulator-checked trajectories; they do not establish English support-routing or unseen-domain reasoning. The code repository is MIT. A code license must not be silently transferred to every weight/data artifact; check their individual cards and the base-model terms before reuse. [Pinned maintainer repository](https://github.com/TianyuCodings/NanoJev/tree/45b629283ddeb3b3784806f352bbf5e97f71dd40).

### JevEmbed: another reminder that embeddings require decision training

JevEmbed is an Apache-2.0 toolkit with synthesis, fine-tuning and inference, and advertises 1.67 million labeled Choice/Score/Noul questions. Its available tuned backbones are much larger than our 22.7M baseline. The existence of an embedding-based decision toolkit is not evidence that raw all-MiniLM cosine solves the same task. Its authored data also require label, license, duplication and task-overlap checks; importing all of it would not establish unbiased evaluation. [Pinned repository](https://github.com/HITsz-TMG/JevEmbed/tree/d331c4b0f5a0f69b92d94b8f5b2f82853ac83277).

## Relevant compact alternatives and size traps

### A concrete genuinely small joint-reader initialization exists

`cross-encoder/ettin-reranker-17m-v1` is a ModernBERT-family pair reader trained by pointwise MSE distillation of retrieval teacher scores, not an action-selection or NLI model. Its card exposes a 256-wide CLS readout with small projection/scoring modules. Public safetensors metadata reports **16,797,440 F32 values** for the backbone artifact; separate Dense/LayerNorm/Dense module files also exist. Their pinned dimensions imply about66,305additional parameters (inferred whole about16,863,745), requiring full local schema verification before a total-size claim. The base encoder has seven layers, width 256 and vocabulary 50,368. Base license is MIT; reranker card is Apache-2.0. [Official reranker card](https://huggingface.co/cross-encoder/ettin-reranker-17m-v1), [base card](https://huggingface.co/jhu-clsp/ettin-encoder-17m).

The maintainer's May 19, 2026 release article reports 267.4 pairs/second for the 17M model on an Intel i7-13700K and describes the full distillation recipe. That is bulk pair throughput for retrieval, not 2–8-option M4 end-to-end latency or commerce decision accuracy. A query-conditioned pair reader repeats work across candidates; parameter count alone does not make it faster than cached embeddings. [Official release article](https://huggingface.co/blog/ettin-reranker).

**Inference:** this is a plausible small initialization for learning the actual decision relation. Using its retrieval scores directly as eligibility would repeat our earlier MS MARCO mismatch. Do not replace the prototype merely because the card is newer or smaller.

### A smaller already task-trained candidate changes the next-step decision

`MoritzLaurer/xtremedistil-l6-h256-zeroshot-v1.1-all-33` has **12,750,594 F16 tensor parameters** in official metadata, roughly25.5MB raw source values or51.0MB if expanded to FP32. Pinned config is six layers,256width,30,522vocabulary and a binary entailment/not-entailment head; licenseMIT. The card's parameter prose is inconsistent with those metadata/config values, so do not repeat it as full-model accounting. The author explicitly did not evaluate held-task zero-shot performance for this small checkpoint. Its training pipeline includesBANKING77/MASSIVE; neither its training-task accuracy nor the larger model's results predict our commerce performance. [Pinned card](https://huggingface.co/MoritzLaurer/xtremedistil-l6-h256-zeroshot-v1.1-all-33/blob/c07f66d9cbf781191bee66edfe8ad7856f045781/README.md), [official metadata](https://huggingface.co/api/models/MoritzLaurer/xtremedistil-l6-h256-zeroshot-v1.1-all-33).

`knowledgator/gliclass-edge-v3.0` offers a jointly label-conditioned alternative: ten-layer384wide ModernBERT-family encoder; official metadata32,705,153F32values or130,820,612raw bytes, Apache-2.0. Its own card reports averageF1around.49 and BANKING.0272, warns NLI works best with one hypothesis, and measures speed on anA6000. It is **not** a promised winner or under100MB in this form. Keep it off the critical path as optional research context, not a secretly budget-exempt product candidate. [Pinned card](https://huggingface.co/knowledgator/gliclass-edge-v3.0/blob/df03993a2ed98e5e4a0d2dd7efbbd105abe874cf/README.md).

### NLI is a meaningful quality reference, with a real storage cost

Moritz Laurer's universal-classification work explicitly trains entailment/not-entailment over natural-language hypotheses across tasks; the linked all-33 card lists NLI and classification sources, including banking77 and MASSIVE. Those overlaps must be reported if evaluated on related sources. A hypothesis about a requested support action is still not identical to a logical entailment task; it needs a fixed reviewed conversion and actual measurement. [Primary paper](https://arxiv.org/abs/2312.17543), [training card](https://huggingface.co/MoritzLaurer/deberta-v3-large-zeroshot-v1.1-all-33).

A particularly important accounting correction: `MoritzLaurer/deberta-v3-xsmall-zeroshot-v1.1-all-33` is **70,830,722 total F16 parameters** according to official Hub metadata, about 141.7MB of tensor values, not 22M total. Its card's backbone-only figure and inconsistent vocabulary wording must not be used as the total. It is a compact quality reference, but already exceeds our 100MB weight target before runtime overhead. `cross-encoder/nli-deberta-v3-xsmall` has about 70.8M float parameters and a three-way contradiction/entailment/neutral head. Neither has been run here. [Xsmall card](https://huggingface.co/MoritzLaurer/deberta-v3-xsmall-zeroshot-v1.1-all-33), [official metadata](https://huggingface.co/api/models/MoritzLaurer/deberta-v3-xsmall-zeroshot-v1.1-all-33), [three-way NLI card](https://huggingface.co/cross-encoder/nli-deberta-v3-xsmall).

Quantizing such a model could reduce tensor storage, but does not automatically meet M4 latency, memory or unchanged-quality targets. Quantization is a separate experiment, not a free repair to a size claim.

## Methods worth borrowing, and methods that do not answer this task

**Unified multiple choice is not a new idea, but is closer to our output contract.** UniMC converts tasks into a common multiple-choice input and trains option masking/prediction objectives with controlled information flow. Its demonstrated model is 235M and its training differs greatly from a short local fine-tune; it does not prove a 17M replica will work. The useful lesson is training on runtime choice structure, not merely attaching a fixed taxonomy head. [UniMC, EMNLP 2022](https://aclanthology.org/2022.emnlp-main.474/), [paper text](https://arxiv.org/html/2210.08590v1).

**Teach no-match as part of the decision problem.** InstructDial §3.5 includes “none of the above” both as a correct outcome after removing the gold choice and as a distractor while retaining the gold. That is primary precedent for exposing absence during learning instead of relying solely on the maximum unrelated similarity. Its large text-to-text models do not prove our small encoder's performance or OOD safety. [Primary paper, §3.5](https://aclanthology.org/2022.emnlp-main.33.pdf).

**SetFit is a useful specialist baseline, not a drop-in unseen-options solution.** Its contrastive adaptation followed by a supervised classifier normally learns a particular label inventory. That is valuable for a fixed router but does not automatically interpret arbitrary new option descriptions without retraining. Code is Apache-2.0. [SetFit paper](https://arxiv.org/abs/2209.11055), [maintainer repository](https://github.com/huggingface/setfit).

**FastFit does not validate our previous abbreviated reproduction or universal routing.** The paper uses batch contrastive learning and token-level similarity for few-shot multiclass classification; its 3–20× figure concerns training speed in its settings. Its class support/training contract differs from a zero-shot caller option bank. IBM's repository is Apache-2.0 but archived as of October 19, 2026. Our prior TOKEN_MATCHING_V1 was FastFit-inspired, not a faithful end-to-end reproduction; failure of that short adaptation neither disproves FastFit nor justifies blindly retrying it. [Paper](https://arxiv.org/abs/2404.12365), [maintainer repository](https://github.com/IBM/fastfit).

## One recommended next action after agent discussion

### Qualify a task-trained tiny conditional reader before inventing another one

Use **ONE** pinned `MoritzLaurer/xtremedistil-l6-h256-zeroshot-v1.1-all-33` candidate against the existing MiniLM cosine control. This tests the highest-value distinction the research identifies: jointly reading a request/action pair with a model trained for entailment, instead of using an untrained routing relation from independent semantic embeddings. Freeze a single reviewed hypothesis construction, preprocessing, token policy, dtype, score extraction and calibration procedure before results. Use its entailment logit/probability in its proper label mapping; do not interpret softmax across offered choices as the probability that any choice is supported.

The raw action description may require a proposition such as whether the request can be handled by that action. This conversion is itself an assumption and must be reviewed prospectively, not rewritten per failed test. NLI training is relevant evidence, not proof that normative support-routing equals logical entailment.

No encoder training, adapter, custom head or automatic fine-tuning fallback belongs in this comparison. A pinned joint-label model like GLiClass can remain a documented future reference, but is not required to answer whether this one small, already task-trained candidate is viable. Keeping the next test to one eligible candidate is more useful than another model-shopping leaderboard.

### What must be measured

The old100-case pack is now inspected regression evidence. Separate calibration from a new reviewed confirmation pack or held-out request family before making a promotion claim. Preserve candidate descriptions, opaque-ID/order tests, no-match cases and omitted-gold cases. Report both forced-choice correctness and useful accepted coverage at the same declared unsupported-acceptance condition. No model gets a different semantic target or a favorable hand-selected reference bank.

Retain the product targets rather than watering them down after failure: at least90%forced choice and85%correct-and-accepted supported coverage, the declared unsupported acceptance constraint, complete 2–8-option end-to-end latency, serialized/live parameter bytes and process memory. Tiny NLI repeats a joint pass per option; pair batching helps throughput but M4 latency remains unmeasured. Its smaller weight file does not prove faster request latency. A20-example unsupported panel yields only a point-count engineering check, not a population risk guarantee.

Use a single predeclared calibration algorithm fit on development only and a complete risk–coverage diagnostic. The forensic oracle finding that even the best scalar cutoff on current cosine scores can retain only28/80correct cases under<=1/20unsupported acceptance is diagnostic evidence against another cutoff tweak, not a new selected production threshold. It must not become the new model's training target or release claim.

### Budget and kill decision

One comparison, one candidate, one hypothesis format, one local scoring budget; no prompt/grid/reference menu. Freeze before model scoring and report every error and resource cost. Stop this small pretrained route if the candidate fails the unchanged quality/coverage/resource targets; do not automatically launch custom training or a second model search from its errors. Any next scope/budget or custom-model decision must be explicit.

Custom17M learning remains a later, conditional hypothesis: a request-option joint reader, shared choice scorer and set-aware learnedNONEoutcome, trained on task-diverse complete option sets including gold-present/gold-removed examples. NONEwould need candidate-set context; a constant independent sentence is not sufficient. UniMC/InstructDial/NanoJev supply methodological precedent, but not a validated17Mrecipe. Starting this now would add architecture, data and optimization uncertainty simultaneously. That is why the agent discussion moved it behind the cheaper task-trained feasibility check.

There is no current evidence that a rare method guarantees smaller, faster and more accurate at once, and no basis for a Jev/Laya victory claim. The immediate recommendation is a scientifically relevant bounded baseline qualification, not a claim of novel Yus weights.

## Freshness and reproducibility

The accompanying source ledger records repository heads, model revisions, metadata observations and caveats. Public metadata are owner-provided and can change; pinned revisions below are the audited snapshots. No GitHub star count, model download count, marketing probability or game showcase was used as a quality ranking. No claim of beating Jev/Laya follows from this research.
