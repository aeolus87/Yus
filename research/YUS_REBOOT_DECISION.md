# Yus reboot decision: change the learned task before changing another threshold

1 November 2026. Research-only decision after three independent investigations and a joint challenge discussion. **Next action: one small, task-trained entailment backend against the current cosine router.** No new training, model-weight download, candidate inference, threshold adjustment or protected-final access occurred in this research pass. The current failed prototype and every earlier failed result remain unchanged.

## What we got wrong

The main error was **task alignment**, not insufficient effort on verification. We moved from a trained fixed banking taxonomy to broad root-pair agreement, then used an unadapted similarity model for changing action descriptions. Those interfaces ask different questions. The original MiniLM card describes semantic-search/clustering embeddings, not a learned guarantee that an offered action satisfies a request. A working SDK did not change its training objective. [Pinned original model card](https://huggingface.co/sentence-transformers/all-MiniLM-L6-v2/blob/1110a243fdf4706b3f48f1d95db1a4f5529b4d41/README.md).

Second, we chose a refusal rule that made the development negatives all disappear, without first establishing useful supported coverage. The maximum of 20 development-none scores was a valid frozen conservative experiment, but a poor assumption about a useful operating point. In acceptance it withheld 56 correctly ranked requests as well as the 11 ranking mistakes. Zero accepted unsupported requests did not compensate for only 13/80 useful supported decisions.

Third, we spent too many rounds on proxy questions and insufficient time establishing a strong task-matched model baseline. Some controls were valuable: continuation-only training showed that weather losses were shared, and complete reference crossing exposed class-specific bank effects. But another reproducible micro-study is not automatically progress toward the intended library. An actual mixed-batch smoke would also have found the collator defect that elaborate archive checks missed.

Fourth, small authored examples and AI review do not establish natural-user reliability. The six-example improvement rule on a 36-case set became impossible when its unseen baseline scored 33/36. Freezing it prevented opportunism but did not make the initial design sensible. Root agreement is not directional action coverage, and a teacher that remains unqualified must not become pseudo-label truth.

What remains useful: the runtime API, explicit input/ID/cache contracts, raw outputs, error accounting, honest quality/resource separation, and one independent implementation/result check. Keep those; remove the endless diagnostic ladder. [Full forensic audit](YUS_REBOOT_FORENSICS.md).

## A decisive bound from the results we already have

Root and verifier independently enumerated the saved scalar top-score acceptance states, including the original tie rule. This is retrospective arithmetic, not a new score, model run or chosen operating threshold.

- The forced-choice ceiling is 69/80. No refusal threshold can make it meet the 72/80 ranking target.
- Even an oracle allowed to inspect the acceptance answers could correctly accept at most **28/80 supported requests** while accepting at most one of the 20 unsupported requests.
- Reaching at least 68/80 useful supported decisions with these scores would accept **all 20 unsupported requests and at least 10 supported mistakes**.

Therefore another top-cosine cutoff cannot satisfy the existing joint requirements on these cases. This does not prove all learned scores or all small models fail. No threshold value was selected, exported or applied. [Saved-score audit](YUS_REBOOT_SAVED_SCORE_AUDIT.json).

## What the primary research actually supports

**Task-aware text/label reading.** TARS trains a shared text/label binary matcher; universal NLI training converts classification into a directional text/hypothesis relation across multiple tasks. These are closer to runtime descriptions than an unchanged similarity encoder. Ordinary NLI is still a proxy for operational coverage, and NLI benchmark improvements do not necessarily transfer to target classification. [TARS](https://aclanthology.org/2020.coling-main.285/), [universal classification](https://arxiv.org/abs/2312.17543), [proxy-task counterevidence](https://aclanthology.org/2023.eacl-main.22/).

**Jointly reading all choices.** GLiClass contextualizes the request and label tokens in one encoder sequence. UniMC trains a unified multiple-choice interface. These are relevant architectural precedents, not proof that a tiny replica will reach their results. GLiClass's own small edge checkpoint has weak results on several tasks; its GPU throughput is not M4 end-to-end latency. Its 32.7M FP32 form exceeds our 100 MB cap. [GLiClass paper](https://arxiv.org/html/2508.07662v1), [edge model card](https://huggingface.co/knowledgator/gliclass-edge-v3.0/blob/df03993a2ed98e5e4a0d2dd7efbbd105abe874cf/README.md), [UniMC](https://aclanthology.org/2022.emnlp-main.474/).

**Learning absence instead of guessing it from similarity.** InstructDial constructs none-of-the-above training examples both by removing the gold answer and by retaining gold with a none distractor. SelectiveNet jointly optimizes prediction and selection. Both motivate appropriate supervision, not a guarantee that an untrained NONE string or new threshold solves unsupported inputs. InstructDial uses much larger models, and a small set-aware head can learn spurious candidate-count/style cues. [InstructDial §3.5](https://aclanthology.org/2022.emnlp-main.33.pdf), [SelectiveNet](https://proceedings.mlr.press/v97/geifman19a.html).

**Calibration cannot manufacture ranking information.** Risk/coverage methods require a declared objective and appropriate data assumptions. Conformal risk control is not a magic label for our maximum-negative rule, nor does its expected-loss result automatically certify conditional accepted-error risk under arbitrary option shifts. [Conformal risk control](https://research.google/pubs/conformal-risk-control/).

**Compression comes after a useful model.** Retained interaction, distillation, lower precision and depth-aware training remain plausible tools. Prior short compression/MaxSim studies do not disprove every version, but no method can be called a free size/speed/accuracy win. Fixed-taxonomy SetFit/FastFit are useful within their scope, not automatic unseen-option solutions. [Five-route review](YUS_REBOOT_METHODS_RESEARCH.md), [competitive/source audit](YUS_REBOOT_COMPETITIVE_REALITY.md).

## The one model we should test next

**Candidate:** `MoritzLaurer/xtremedistil-l6-h256-zeroshot-v1.1-all-33`, pinned revision `c07f66d9cbf781191bee66edfe8ad7856f045781`, author-declared MIT license.

It already learned a binary entailment/not-entailment task across NLI and classification sources. In plain language: instead of asking “do these sentences look similar?”, ask “does this request support this proposed action?” That is a better-matched hypothesis, not an established equivalence to business policy.

Author-hosted tensor metadata reports **12,750,594 parameters**, six layers/width 256, versus the current 22,713,216-parameter encoder. Source tensors are FP16; live FP32 parameter arithmetic is **51,002,376 bytes**. Actual serialized bytes, full loaded schema and runtime memory still need local measurement. The card's copied backbone/vocabulary prose is inconsistent with the metadata/configuration. Root independently fetched and pinned the primary metadata; no weights were downloaded. [Pinned metadata check](YUS_REBOOT_METADATA_CHECK.json), [pinned author card](https://huggingface.co/MoritzLaurer/xtremedistil-l6-h256-zeroshot-v1.1-all-33/blob/c07f66d9cbf781191bee66edfe8ad7856f045781/README.md).

Important contrary evidence: the author explicitly reports **no held-task zero-shot evaluation for this tiny checkpoint**. Its listed trained-task results include BANKING77/MASSIVE. We cannot borrow the larger universal model's headline gains, call those corpora unseen, or promise that this checkpoint will beat our commerce router.

Use the current request as premise and exactly one reviewed assertion template, proposed as `The user is requesting this action: {option text}.` Verify label IDs and use entailment-minus-not-entailment logits, not softmax across offered choices. The model must score all 2–8 descriptions; batched pair inference still multiplies work. Fewer parameters do not prove lower full-request latency or permit credit for static option embeddings this method cannot reuse.

The control is the current unchanged MiniLM cosine model. Do not include a checkpoint tournament. GLiClass FP32 is documented as a larger quality reference but is **off the next critical path and not promotable under the existing size budget**. No silent FP16/quantization waiver. No custom Ettin training, new head, distillation or automatic fallback is bundled into this comparison.

## How the next comparison avoids our earlier mistakes

This is a proposed protocol, not an executed experiment or final frozen settings file.

1. Keep the real runtime-choice interface and explicit English scope. Preserve existing 40 development/100 inspected acceptance cases as development/regression evidence; never call the old 100 fresh confirmation again.
2. Prepare and seal a new source/family/description-separated confirmation cohort before candidate outputs. Proposed size is 200 supported and 100 unsupported requests, including close competitors and omitted valid actions. This is preparation for the model comparison, not a new standalone audit milestone. Human-authored/annotated source material is preferred; any AI-authored supplement must be separately labeled and limits retained. Without human operational validation, claims remain research-only.
3. Use one coverage-first calibration rule on development only: the largest threshold retaining at least `ceil(.95*n_supported)` ALL supported top scores. Do not condition that quantile on correct answers. Specify order-statistic and tie behavior exactly. With 20 distinct supported scores, retaining 19 is the second-smallest score, not NumPy's lower-five-percent quantile. A new threshold policy applies identically to both compared models; old-profile results remain a separate historical view. Otherwise model and policy changes would be confounded.
4. Report development ranking, useful coverage, accepted supported mistakes and unsupported acceptance together. If the candidate cannot meet the joint feasibility requirements there, close it before opening fresh confirmation. Do not try another template or threshold.
5. Seal the one candidate profile and open confirmation once. Retain the current product floors: at least 90% supported forced-choice correctness, 85% correct-and-accepted supported coverage, at most 5% unsupported acceptance, full-handler p95 at most 20 ms, serialized/live weights at most 100 MB and measured process RSS at most 1 GB. Report accepted supported mistakes; the agents additionally propose a 5% bound, which would be a stricter new prospective condition, not an already-tested old gate. All finite-sample results remain engineering checks, not population guarantees.
6. Compare identical requests/options for both models and report per-operation/candidate-count outcomes, ID/order stability, limits and cold/changed-option costs. Passing absolute targets is not itself a claim of beating Laya/Jev. A comparative improvement claim needs a prospectively specified paired effect/uncertainty rule that remains attainable near the observed baseline ceiling.

Useful future data lead: Google's **SGD/SGD-X** provides human/crowd-authored dialogue plus native intent descriptions and five crowd-written schema variants. It directly addresses our action-description/reference robustness problem. It is not production traffic, and persistent dialogue state is not automatically the current utterance's requested action. It needs a pre-score, context-preserving eligibility/label construction and source/license pin before use; do not silently turn ambiguous turns into coverage labels. It is a candidate confirmation source, not downloaded or scored here. [Primary repository and CC BY-SA 4.0 terms](https://github.com/google-research-datasets/dstc8-schema-guided-dialogue), [dataset paper](https://arxiv.org/abs/1909.05855).

Budget: one eligible checkpoint, one template, one calibration rule, zero training, at most one implementation day and one hour of model work. One integrated adapter/input/score smoke and one independent result check. If quality, feasibility or resource gates fail, close this candidate. Do not automatically start another model, custom training, more diagnostics or compression.

## What follows only if evidence supports it

A future original Yus modeling contribution could use a compact joint reader with complete-option-set supervision and an explicitly learned no-match outcome, including both gold-present and gold-removed examples. A 17M Ettin initialization is a possible foundation, but raw retrieval distillation does not make it an action classifier. Its modular projection heads must be counted too. No qualified training corpus/local recipe has been demonstrated, so this is conditional future work, not the next experiment.

There is no evidence yet that we beat Laya or Jev. Jev's TypeScript client is not its proprietary neural model. Laya's specialized training results and base zero-shot results must not be mixed. Published benchmark numbers, game demonstrations, “small” names and GPU-throughput headlines are not matched local decision quality. [Competitive audit and 25-source ledger](YUS_REBOOT_COMPETITIVE_REALITY.md).

## Agent decision record

- The methods researcher initially favored joint-label models as the best architectural match, then selected the tiny pretrained NLI candidate as the cap-eligible first test.
- The verifier initially proposed training a directional 22.7M action matcher, then agreed that a properly trained pretrained model should be checked before spending another data/training cycle.
- The competitive researcher initially proposed a custom roughly 17M complete-set reader, then agreed to defer it because architecture/data/optimization would change together.
- Root decision: **one tiny task-trained NLI candidate against the current cosine control, with no GLiClass branch or automatic training fallback.** Preserve the quality/resource targets and distinguish evidence from promises.

The three initially independent investigations and their source ledgers are retained. Agents used separate contexts on the same host, not independent laboratories or human review. This pass changed no runtime model/profile, ran no inference and opened no protected final data.
