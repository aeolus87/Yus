# One small experiment pipeline

The runner reuses one path for validation, smoke testing, frozen inputs, training, calibration, development gates and evaluation. It never promotes a model automatically and has no stage that opens the existing protected 300-case confirmation.

Run from the repository using its existing model environment:

```sh
uv run --no-sync python -m yus.experiment_pipeline run \
  --config benchmarks/experiments/applicability-bce-v1.json \
  --output benchmarks/runs/my-experiment-01
```

The checked-in configuration references the repaired training-only seed and its explicitly unqualified, hash-bound evidence. **It stops at data validation.** Do not change a status flag to unlock training: the next input needs a qualified larger corpus and explicit family-separated splits. Existing 33 reviewed source units do not provide that corpus. The proposed 100/40/60/100 train/development/calibration/evaluation floors are engineering configuration choices, not statistical power calculations or guarantees.

A separate command verifies the engineering mechanism without using real source examples:

```sh
uv run --no-sync python -m yus.experiment_pipeline smoke \
  --device mps \
  --output benchmarks/runs/my-artificial-smoke-01
```

Use `--device cpu` if MPS is unavailable. This uses three artificial cases with 2, 8 and 3 options: positive, no-match and multiple-valid. It performs one real optimizer step, verifies finite gradients and actual changes to word embeddings and a transformer block, writes a safetensors checkpoint, reloads it and compares scores. Original-baseline and saved-artificial-checkpoint scoring are then exercised in separate fresh processes. The known unused BERT pooler is the only permitted missing-gradient exception; its tensors are identified independently of library wrapper names. This is neither a candidate training run nor an accuracy benchmark; it cannot unlock a failed real-data gate.

## Stages and outputs

Each run gets a new directory; an existing directory cannot be overwritten or resumed. Every stage has a started marker and a result or failure record. `report.json` names the outcome and actionable issues. Worker logs and partial checkpoint artifacts are preserved on failure; there is no silent retry, replacement dataset or fallback model.

1. **Config/data:** strict settings, exact valid-option sets (including empty and multiple), unique IDs/descriptions, declared language/review/license policy, qualified evidence bound to the exact dataset, explicit split counts, normalized request overlap and source/API/edit/twin/paraphrase lineage separation. Tokenizer audit enforces raw request <=128 and action <=48 tokens, prefixed input <=256, no truncation. License/language declarations are checked, not proved true.
2. **Freeze:** hashes of settings, dataset, qualification, executable code and pinned local encoder assets, plus installed package versions. Missing local assets fail explicitly; the worker does not download a substitute. Inputs are checked before and after every worker process.
3. **Artificial smoke:** mixed-batch full encoder optimizer/save/reload mechanism check on the frozen code/assets. Its artifact and status are separate from the trained candidate.
4. **Train:** one fixed seed/step budget; role-marked shared MiniLM plus two scalar parameters; no checkpoint tournament or validation-based selection. Cases share total loss mass, with balanced positive/negative pair mass when both exist. Every compatible action is positive. The encoder is updated, not only scale/bias. Final weights and manifest are bound independently to the immutable training result before scoring.
5. **Calibrate/develop:** original raw MiniLM and candidate run in separate processes. Each gets its own threshold from calibration only: largest cut retaining `ceil(.95*n)` of ALL supported top scores. Equal-score ties abstain at margin <=1e-7. Development checks actual correct acceptance, supported mistakes and unsupported acceptance; retention is not useful coverage. Candidate must meet absolute targets, not regress supported ranking/useful coverage/wrong acceptance, and improve unsupported acceptance. If it fails, evaluation scoring never starts.
6. **Evaluate:** score the configured research evaluation split once with sealed thresholds. Apply the same quality/resource/baseline comparison rules. Fewer unsupported acceptances is the declared benefit for this experiment; a baseline with zero unsupported errors cannot be improved on that count, and a tie does not establish benefit. Results are descriptive engineering evidence, not a population guarantee or competitor ranking. No automatic deployment or protected-final evaluation follows.

Model work has one wall budget covering the workers; timeout/failure preserves the record. A fixed seed records one run's recipe but does not guarantee bit-identical MPS training across environments.

## Corpus contract

The dataset JSON needs `language: "en"`, `label_policy`, `annotation_status` (`human-reviewed` or `AI-reviewed-provisional`), a `licenses` mapping keyed by source, and `cases`. Every case contains:

- `id`, `request`, `options: [{id, text}]`, `valid_option_ids: []` or the complete matching set.
- `split`: `train`, `development`, `calibration` or `evaluation`.
- `provenance`: `source`, `source_unit`, `lineage_group`, and applicable `api_family_key`, `edit_lineage`, `paraphrase_group`, `twin_group`. All descendants of each group stay in one split.

Every split needs supported and no-match examples. Pair menus and schema variants are not independent observations. The qualification JSON needs a `qualified` or `provisionally_qualified` status, nonempty boolean `gates` all true, and `dataset_sha256` for these exact bytes. This is an evidence interface, not a semantic truth detector: upstream label review and source licensing still require real checking. AI-only qualification remains provisional in reports.

Training receives only the training cases. Calibration and development workers receive only their own split; evaluation cases reach a worker only after development passes. Schema/lineage validation reads the configured research dataset before training; that validation is not a model evaluation. The unrelated protected 300-case file is explicitly rejected before reading.

## Resource accounting

Full FP32 parameters include the 22,713,216-parameter shared encoder and two scalars. Serialized weights and live parameter bytes must each fit 100,000,000 bytes. Inference RSS must fit 1,000,000,000 bytes; training/smoke process RSS is reported separately and never used as a stand-in for inference memory.

Each fresh score process keeps individual full-handler timings: initial cache-cleared calls (including first-seen shapes), explicitly warmed cached calls, and later changed-option cache-cleared calls. All three p95 values must meet 20 ms. Tokenization, validation, option encoding when uncached, query encoding, scoring, current-ID mapping and synchronization are included. Startup model loading is reported separately. MPS current/driver allocation figures are separate overlapping views, never added to RSS. These measured p95s do not guarantee every future request meets 20 ms.

## Status meanings

- `blocked`: prerequisite evidence/data contract failed; no model worker should have run.
- `failed`: execution error/timeout; inspect the named stage/log.
- `candidate_rejected`: a completed quality/resource/comparison gate failed.
- `engineering_smoke_passed`: artificial training plumbing works; candidate remains ineligible.
- `research_gates_passed`: configured research evaluation passed; promotion remains disabled.

Meaningful tests exercise early worker suppression, protected input rejection, data and lineage mistakes, full valid sets, independent calibration, checkpoint tampering, immutable results, cold-option costs, heldout regression and a successful fake-worker stage flow. Real-model smoke separately verifies optimizer gradients and serialization rather than mocking them.

## View saved runs

Run `uv run --no-sync python -m yus.dashboard_server --port 8788` and open `http://127.0.0.1:8788/runs.html`. The journey site links to the same dashboard. A background indexer imports saved pipeline reports/stage markers into `benchmarks/runs/run-history.sqlite3`; future run directories appear automatically while the server is running. Original scientific reports remain authoritative, and the SQLite history survives removal of source folders.

The app shows run/type/status/time/duration/progress/outcome plus stage details, checks and recorded cohort measurements. It separates artificial smoke checks from model qualification and imports a few explicitly labeled earlier studies. Run history is read-only. The owner-protected Review examples page stores separate annotations and cannot start training. See [site operations and persistence](../site/README.md) for the temporary Cloudflare link and storage details.

## Seed contract repair

Reproduce with `uv run --no-sync python -m yus.seed_repair`. This reads only the
existing frozen source packet, blind AI review, source assessment, reviewed seed
and pinned license evidence. It checks complete eligible/quarantine coverage,
exact visible inputs, complete reviewed valid sets, lineage and input hashes.
It writes `benchmarks/challenges/applicability-v1-training-seed.json` and the
qualification/verification records in `research/applicability-v1/`. Original
review and seed artifacts stay unchanged.

All 33 already inspected cases are reserved for **training only**. They contain
five no-match and two multiple-valid examples; all four native-label conflicts
and seven quarantined examples are preserved. Replaying saved labels is not a
new independent semantic review. Language and license metadata retain the
original provisional scope and upstream lineage caveats.

The repaired seed clears `case_schema`, `label_contract`, `licenses` and
`qualification_binding`. The new `seed-contract-repair-01` attempt still blocks
at data validation: the original conversion failed qualification, training has
33/100 cases, and development/calibration/evaluation have 0/40, 0/60 and 0/100.
There are no model workers or protected test reads. The unchanged configured
floors require at least 267 additional usable examples, with full-set review and
family separation; that count alone cannot qualify the corpus. Previously
inspected rows must not be repackaged as fresh heldout evidence.

## Owner-policy corpus v2

The owner-reviewed snapshot is `benchmarks/challenges/applicability-v2-owner-seed.json`.
It takes final labels from the SQLite export in `research/applicability-v2/owner-review-snapshot.json`,
records review revisions/AI exposure, preserves previous AI labels, and reserves all
33 cases for training. It does not overwrite the historical seed.

`python -m yus.corpus_v2` prepares the pinned-source blind review construction.
Source manifests include download URLs and SHA-256 values; large downloaded source
files stay ignored. Reproduction requires those exact local files and the pinned
local tokenizer. The construction groups all raw variants before filtering by
original API name, exact description aliases, normalized requests and known service
families. Both archived and current review exposures are training-only. Known links
are blocked; unknown upstream paraphrase lineage is not certified absent.

The v2 packet has 450 new attempts. Native menus with 2–8 actions remain intact.
For one-action sources, exact native peer descriptions are added from preassigned
bundles of up to four unseen components. The final menu is independently reviewed;
its upstream answer is never assumed correct. These are derived research tasks,
not an official When2Call benchmark. Heldout tasks are When2Call-derived; mixed SGD
training does not establish SGD-heldout generalization.

The original protocol/construction, a pre-semantic-result whole-group amendment,
and final construction are all retained. The amendment moves one deterministically
selected eight-case evaluation bundle to training to satisfy the original minimum
of five groups; no minimum was relaxed and the blind packet stayed identical.
Effective review attempts are 108 train, 80 development, 100 calibration and 162
evaluation, plus the 33 owner seed rows. The fixed selection never uses model
outputs or semantic outcomes.

Two isolated AI reviewers cover the complete packet under the owner's literal-text
policy. A third isolated review resolves disagreements without seeing the first
two choices. Raw initial agreement is retained as its own qualification gate,
even after adjudication. No disagreement is silently deleted. Final outputs remain
AI-reviewed-provisional overall, with owner authority recorded on the 33 seed rows.
`python -m yus.corpus_qualification` checks bindings, complete review coverage,
quorum, diversity, counts, support types, known overlaps and the separately bound
independent structural verification before writing immutable dataset/qualification
artifacts. No model is loaded by this qualification step.

The finalized v2 corpus contains 470 retained cases (33 owner-reviewed plus 437
new provisional cases), with 13 new attempts quarantined. Initial independent
agreement was 437/450; adjudication did not change that raw agreement figure.
The separately bound verifier reproduced the source graph and final label joins.
All data/token checks passed without truncation; the software suite had 146 passes.

The single real run is `benchmarks/runs/pipeline-v2/applicability-bce-01`, configured
by `benchmarks/experiments/applicability-bce-v2.json`. After 200 training steps,
it was rejected at development: baseline versus candidate forced choices 58/61
versus 34/61, useful accepted answers 52/61 versus 34/61, and no-match acceptance
10/19 versus 17/19. Candidate first-pass/cached/changed-option p95 times were
24.47/5.55/23.59 ms. It retained 22,713,218 parameters and 90,865,944 serialized
weight bytes, within the size limit, but failed quality and noncached latency.
The 150 research evaluation cases were not scored, the protected confirmation
was not opened and the default model was not promoted or replaced. The cause
of the regression is unestablished. Frozen summary: `research/applicability-v2/experiment-result.json`.

## Investigating the v2 regression

Evidence is in `research/applicability-v2-investigation/`, including preregistered
plans, all outcomes, primary-source research, independent verification and the
original worker source. The targeted diagnostic used saved train/calibration/
development jobs only. The 150-case evaluation split was never scored.

A matched weight/input-format diagnostic gave development forced ranking:
original/raw 58/61, original/prefixed 59/61, failed/raw 47/61 and failed/prefixed
34/61. Affine scoring was controlled separately from input prefixes. Original
and failed calibration/development scores reproduced the saved trial exactly.
This falsifies a prefix-only explanation and demonstrates a weight/format
interaction; it does not by itself identify one mechanism.

The head used `score = softplus(raw_scale) * cosine + bias`. Its scale moved only
from 1.3133 to 1.3164 and bias to -0.00233, restricting sigmoid probabilities to
roughly 0.211–0.788 even at cosine extremes. This creates pressure for extreme
geometry. It is not a proof that BCE generally fails, and positive scale/bias
cannot repair frozen rankings or create information for a retention cutoff.

Fitting those two scalar parameters on original prefixed TRAIN features only,
under the exact same case-weighted objective, converged to scale 11.07145 and
bias -4.72973. Loss fell from 0.70804 to 0.41549 without changing embeddings.
A single fresh 200-step control then changed only this initialization. It reached
59/61 development ranking, 55/61 correct accepted answers and 9/19 unsupported
acceptances. That matches the original PREFIXED ranking rather than proving an
independent ranking gain. It still fails the unsupported-acceptance target.

The first batch guard stopped after training because its naive Random(87)
reference omitted RNG consumption during library/model/AdamW initialization.
The exact initialization-aware reference matched all 200 saved control batches.
The failed guard, verifier decision and timestamped amendment were preserved;
only the unchanged saved checkpoint was scored afterwards. No retraining or
parameter change occurred. Historical dropout masks were not logged, so exact
historical mask identity cannot be independently established.

Exported feature arrays independently confirmed the geometry change: failed
prefixed development-query mean off-diagonal cosine 0.8033 became 0.0862 in
the conditioned control; query/action centroid cosine changed from -0.9335
to +0.5291. These observations support conditioning-related feature distortion
in this run, not a universal shortcut theorem. Training still fit its known
families much better than heldout families.

A separate engineering issue inflated latency: the experimental worker encoded
uncached actions serially, while the existing default Router already batches.
Fresh serial/batched/batched/serial tests on the same 80 cases gave first-pass
p95 34.13/15.28/13.93/25.73 ms. All decisions matched; maximum score difference
was 1.35e-7. This supports restoring batching in the worker, not claiming a new
speedup to the already-batched default API. Timing remains hardware/sample-specific.

The remaining target is refusal compatibility. On inspected development data,
a global score cutoff could not meet the useful-answer and false-acceptance
floors simultaneously. Any new small rejection head must be trained separately
without disturbing the proven picker, calibrated independently, and tested
under a newly frozen recipe. It is not yet an implemented/qualified accuracy fix.

Relevant primary evidence includes [SigLIP](https://arxiv.org/abs/2303.15343),
[feature distortion under fine-tuning](https://arxiv.org/abs/2202.10054),
[L2-SP preservation](https://proceedings.mlr.press/v80/li18a.html), and
[SelectiveNet](https://proceedings.mlr.press/v97/geifman19a.html). Their experiments
are not Yus benchmarks. The source-by-source research record states which
recommendations are direct observations, mathematical facts or transfer hypotheses.

Historical investigation source is committed at `eb4913b`. Later batching changes intentionally invalidate old experiment source freezes in the current checkout; replay from that commit, never rewrite the old seals. The experimental worker now uses the verified batched preparation method; the default runtime already did so.

Prior pair-head evidence was checked before recommending a refusal readout: `benchmarks/results/pair-probe-v1-summary.json` failed advancement. Its mean false-acceptance reduction was 0.03998 versus cosine and 0.03061 versus its affine control, below both 0.05 targets. A selected-action applicability readout has a different target, but closely related features; no success is presumed. See `research/applicability-v2-investigation/next-step.json` for the proposal, overfitting risks and required preregistration. No further training was executed.

## Frozen-picker reliability v1, 2 November 2026

The fixed original raw encoder/argmax was preserved. One 770-feature linear acceptance head (771 float64 coefficients after folding train-only scaling, 6,168 numeric bytes and 6,676 serialized bytes) fit selected-winner membership in the full valid set. Recipe: fixed C=.01 L2, lbfgs, tol1e-8, max_iter2000, no class weighting. Seven leave-one-lineage-group-out diagnostics fitted scaling inside the fit partition; pooled OOF thresholds were descriptive, not deployable. Raw cosine and a two-feature top-cosine/gap explanatory head used the same joint calibration rule; neither could rescue the failed candidate.

The first launch stopped before model loading because approval still bound the code before a reporting-only metadata edit. That empty-stage report and original review are preserved. The current source was independently reviewed and rebound before the sole real experiment. `benchmarks/runs/reliability-v1/frozen-picker-02` completed in about eight seconds and was rejected at calibration. No feasible cutoff retained >=62/72 correct supported answers while accepting <=3 wrong supported answers and <=1/27 unsupported requests. Best error-constrained diagnostic correct acceptances were main20, cosine24, score/gap control49. These diagnostic endpoints are not selected deployment cutoffs.

Training in-sample was95/104 correct accepted under error caps, but pooled out-of-group diagnostics kept25/104. This suggests poor transfer but does not isolate high-dimensional overfitting from source/domain/prior shifts. Group sizes68,48,12,8,3,1,1 place82.27% of training rows in two groups. Descriptive inverse concentration is2.78 groups; this is not an effective independent sample size or proof of causation. Audit train-only diversity/label consistency before any new collection, preserving all heldout assignments.

`research/reliability-v1/` stores the immutable plan/review, stopped preflight, complete score frontiers, replayable vector features, heads, exact source/asset seals, independent reconstruction/refit verification, summary and training diversity audit. Development was not encoded/scored by this experiment; reserved evaluation and protected confirmation stayed unscored. No encoder, picker, threshold or default model was changed. The dashboard distinguishes the diagnostic calibration endpoint from a qualified profile.

## Training target audit, 2 November 2026

Two fresh isolated request/menu-only reviews covered all141training rows. Reviews were sealed before joining existing labels:139/141exact reviewer agreement,138bothmatchlegacy,2disagreementsand1shared departure from an owner-reviewed bus example. Eighteen rows have ambiguity flags; no labels were changed. AI agreement is not correctness or a population label-error rate.

Independent triage found a recurring distinction between a matching core operation and unclaimed required qualifiers (hourly, outputlanguage, datefilter/pagination, humanactivityfactor, JSON). Missing argument values remain askable later. Alternative intended operations do not automatically justify unioning possible action sets. Existing owner authority is preserved.

Exact pre-tokenizer graph replay verifies all141original group assignments. The68-row group contains41training-only components,55menus,160descriptionsand8SGDservices plusWhen2Call;64chosen BFS paths USEoffpacket connectors. This is not a proof those particular offpacket paths are necessary. Outside-TRAIN connectors are needed to unify the41components, but this does not establish semantic independence of those components. The48-row group is oneBanks_1menu with2descriptions. Therefore82%in2lineagegroups does not mean2capabilities or prove diversity alone caused regression.

The inactive `literal-capability-v2-draft` records independently requested outcomes and every required condition, including explicit/not_claimed/contradicted/unknown judgments with literal evidence. `capability_contract.py` checks exact request/menu hash binding, complete option/outcome/condition judgments and anchored quotes. It rejects silent qualifier omission, uncertainty-as-None and ambiguous-intent-as-unioned-gold. It cannot detect omitted user requirements or prove semantic entailment of quotes, so independent semantic review remains necessary. No current pipeline policy or dataset has been switched to this draft.

A training-only gap register, inactive clarification and collection specification are in `research/training-audit-v1/`. True provider/API/version provenance, explicit unknown identities, pre-menu source reservations and within-split distractor pools address the mechanical grouping issue; namespacing alone does not establish independence. A new target needs fresh qualification/reservations before an interaction-aware method can be selected. No model training/scoring, policy activation, relabeling or accuracy gain occurred in this audit.

The SQLite run verifies saved audit evidence and guard tests, then stops at target readiness. Recorded stage times cover verification of saved artifacts, not original agent review or source reconstruction effort. The source graph is archived losslessly as a3.5MBgzip plus SHA bindings; raw33MBJSONL is locally retained and specifically gitignored.

## Research review before the next move, 2 November 2026

Primary-source research and a separate methods/evaluation review are archived in `research/next-move-review-v1/`. No collection, annotation, model load, training, scoring, calibration, policy activation or runtime changes were performed.

The immediate recommendation is a requirement-to-evidence feasibility pass on existing training cases. This tests whether the declared runtime input supports a stable target; it is not a fresh model benchmark. Distinguish explicit support, explicit incompatibility, an under-specified description and unclear user intent. Missing argument values are a separate call-readiness flag. The When2Call response-behavior task does not directly supply gold labels for capability after clarification. An unmentioned feature in a short description does not establish actual API incapability.

CheckList and Contrast Sets support targeted behavioral tests, including meaningful qualifier changes and meaning-preserving controls. Related cases must remain together, and authored diagnostics must be reported separately from naturally observed requests and genuinely source-heldout performance. VariErr supports explanation validation and preserving plausible interpretations rather than treating reviewer agreement as correctness. These studies support methodology, not a predicted Yus accuracy gain.

NevIR and its reproduction show that joint token interaction is plausible but insufficient: results differ across models and narrow fine-tuning can fail to transfer or damage general retrieval. FollowIR likewise distinguishes instruction following from standard ranking metrics. Neither study establishes that a small joint reader meets Yus capability, refusal, latency or size requirements. Ranking correctly between valid candidates is also distinct from knowing that no action is valid.

A metadata-based size check finds 4,386,049 parameters for the smallest reviewed TinyBERT joint scorer. Adding its FP32 weights to the current 22,713,216-parameter encoder requires at least 108,397,060 bytes, above the existing 100,000,000-byte total weight cap. Replacing the model, sharing weights or quantizing would be separate experiments. Published GPU throughput does not establish M4 end-to-end p95.

For a fixed rule and independent IID Bernoulli outcomes, zero failures among 19 observations has a one-sided 95% exact upper bound of about 14.6%, and zero among 27 about 10.5%. The often-cited 59-zero-failure illustration addresses only one preselected 5% bound under those assumptions; it is not a dataset size requirement or certification recipe for clustered, shifted, adaptively reused data or multiple gates. Learn then Test explicitly accounts for calibration-based threshold selection and error targets; our old empirical gates are not that statistical procedure.

After target/input feasibility is established, freeze a bounded source inventory, genuine provenance and fresh reservations before any new collection or candidate scoring. Only then select one budget-eligible method against unchanged simple baselines under the same target. All existing labels, owner decisions, splits, failed results and model defaults remain unchanged.

## Requirement-to-evidence feasibility pilot, 2 November 2026

The preregistered existing-TRAIN pilot uses all 18 previously flagged cases plus 18 disjoint controls matched by source, menu size and deterministic hash, without model scores or valid sets in matching. Two fresh isolated agents reviewed only requests and descriptions, independently extracting outcomes, required conditions and anchored evidence. Both complete reviews were validated and sealed before comparison or native-schema lookup.

Reviewers assigned identical full per-option evidence states in 31/36 cases and identical individual states in 104/110 action assessments. These are provisional documentary judgments, not model accuracy or gold-set agreement. Both identified some documented support in 12 cases, including ambiguous-intent cases; only 15 cases had determined full description-based sets in both reviews. A known supported action can coexist with an undocumented alternative. Peer review of all 36 cases found remaining argument-value/condition and caller-output ambiguities. No legacy labels were corrected or replaced.

Native extraction matched 81/110 runtime descriptions within selected source units; 29 unmatched actions remain unknown in this extraction, including augmented/variant provenance, not capability negatives. The verifier independently inspected five selected pinned SFT records. Three explicit omission witnesses are: local_weather_api `tp` (hourly) and `aqi`; EcoIndex `date_from`, `date_to`, `size`, `page`; and forest prediction `include_humans`. All were absent from the short runtime descriptions. Generic `lang` and `format` parameters do not, by themselves, establish Spanish and JSON. These findings establish omitted documentation, not live API behavior or the cause of the entire earlier regression.

Three pilot-informed static input prototypes cover every native parameter dimension in those contracts and use 39, 41 and 27 tokens including special tokens under the pinned tokenizer, with no truncation and the unchanged 48-token action limit. Dimension coverage is not lossless preservation of types, defaults, requiredness or ranges. Prototypes remain inactive, with original corpus, labels, owner decisions, splits and runtime preserved. No encoder was loaded, scored or trained; only tokenizer metadata was used.

The next candidate is an input-representation fix, not a new architecture: qualify a fixed query-independent compact-contract construction rule across eligible actions, explicitly handling unknown and overlong inputs. Then preregister an original-frozen-encoder old-versus-enriched comparison on appropriate fresh reserved sources. These selected TRAIN prototypes cannot provide independent confirmation. The SQLite history verifies saved pilot evidence/tests and stops at compact-input readiness; recorded stage times are verification overhead, not reviewer effort. All artifacts and independent assessments are in `research/requirement-pilot-v1/`.

## Compact contract qualification and frozen input trace, 2 November 2026

A fixed source-only curation protocol accounted for 58 scoped native contracts and 221 fields, corresponding to 81 matched occurrences among 110 options in 36 selected training menus. Exact repeated native matches were normalized by complete scoped contract content before curation; all provenance and full originals remain in the sidecar. SGD scope includes only the selected intent’s required/optional/result slots. The source curator saw no requests or model outputs. An independent reviewer sealed a critical-fact inventory before opening the candidate, then reviewed every fact and readiness-only disposition. Deterministic rendering is not automatic semantic extraction or an optimal compressor.

Semantic review passed 57 contracts and retained one incomplete source. Actual pinned tokenization without truncation left 34 qualified descriptions, 23 overflows and one unresolved contract. The unresolved rendering also exceeds the limit; primary failure statuses are disjoint. Only 40/81 matched occurrences and 6/36 complete menus were covered. Unknown and overflow options were not removed or silently replaced by old text. No correction round was needed or used, and no rewrite was performed merely to salvage token coverage.

Two fresh request/enriched-description-only reviews plus semantic peer review endorsed three complete reference sets: diagnostic-01 none, diagnostic-02 option-2, diagnostic-06 none. The other three reference menus remained excluded for undocumented or unclear conditions; all exclusions were frozen before inference. New enriched-contract references were held fixed across both arms. Old text deliberately has less documentation, so the trace is not old literal-policy accuracy. Only one supported case remains, and none of the three strong schema-omission witnesses survive this cohort.

The original raw pinned 22,713,216-parameter encoder ran in four fresh score-only processes in old/enriched/enriched/old order. Repeated-arm scores match exactly. The single supported case selects its reference in both arms, with raw margin decreasing from 0.222851 to 0.096100. No corrected choice was observed. Raw top scores on the two no-match references decreased from 0.055278 to 0.022170 and 0.274580 to 0.221529, but no cutoff was fitted or tested, so these are not acceptance or refusal results.

Three-case first-handler p95 observations were 778.73/94.17 ms for old inputs and 98.64/97.40 ms for enriched inputs. Cached observations were about 5 ms and empty-cache changed-input observations about 8–10 ms. These startup-dominated tiny cohorts are preserved, not discarded or treated as a 20 ms resource qualification, reliable percentile estimate or comparative speed claim. No model training, extra head, threshold fitting, calibration/development/evaluation scoring, policy activation, promotion or owner-label/split change occurred.

`research/compact-contract-v1/` contains the rule/plan, complete manifest, presealed independent inventory, semantic review, overflow and all-menu coverage, blinded references/exclusions, exact inference approval, saved worker outputs, asset/package/code freezes and independent trace verification. Close this microcohort rather than repeatedly rerunning it. Next compare source-only compact-text and structured-capability representations on the same complete contracts for preservation, ambiguity and coverage; structured input changes the SDK/input contract and still needs query interpretation. This one verbose rule’s limited coverage does not prove a universal 48-token impossibility. Fresh-source model evidence remains necessary.

## Matched sentence versus named-fact input study, 2 November 2026

This source-only study compares one fixed sentence serializer with one fixed minified `name`/`role`/`value` JSON serializer. Both consume exactly the same ordered, self-contained fact values. Meaningful names and roles must already be expressed in each value, so named keys cannot secretly supply capabilities missing from the sentence arm. This is a comparison of these two packaging choices, not all possible structured encodings or a new SDK design.

The researcher consulted primary JSON Schema, SGD and tokenizer documentation. The independent verifier sealed criteria before opening the proposal, approved the exact protocol and renderer before curation, and independently inventoried 58 contracts, 221 fields, 269 critical facts and 1,919 normalized source leaves. Requiredness/default bindings can stay in native readiness sidecars only when they add no routing capability or restrictive domain. Unspecified values remain unknown, with routing ambiguity distinguished from omitted-argument execution uncertainty. Every nested source leaf, including empty containers, receives an explicit disposition.

The first shared ledger preserved types and finite domains but failed the agreed projection protocol: repeated schema/type narration, readiness-only bindings in selector text, wire-name boilerplate and inconsistent unknown-qualification rationales. Both researcher and verifier identified these defects before token measurement. The first ledger, exact renderings and reviews remain sealed. The single allowed correction round addresses those source/protocol defects across the entire population, with no token, coverage, query, label or model feedback. There is no repeated rewrite to rescue size-limit failures.

Only after the corrected semantic review is sealed may the measurement script count full serialized inputs with the pinned MiniLM WordPiece tokenizer, including JSON keys, punctuation, escaping and special tokens, without truncation. Repeat encodings must match token IDs and digests; uncased normalization means decoded text need not equal the original. Full-menu coverage is computed later from a frozen membership projection retaining every unmatched option. No encoder weights, inference, training, thresholds, runtime activation or legacy label/split changes belong to this study. Artifacts and reproducible source-only accounting code are in `research/representation-comparison-v1/`.

Final independently reproduced results: sentence inputs qualify 33/58 contracts, 40/81 matched occurrences and 6/36 complete menus; full named JSON qualifies 6/58, 6/81 and 2/36. All 110 options, including 29 unmatched, remain in denominator accounting. Both renderings receive 56 semantic passes, one failure (049 incorrect default-to-fact mappings) and one unresolved result (058 mutation scope). These failures remain unqualified after the sole correction. Median exact counts across all58 are44 and145.5; no unknown tokens occurred, but uncasing is not literal-lossless or proof of comprehension. Sentence maxima424/JSON960 and overlong tokenizer warnings are preserved without model execution. This comparison does not establish a model quality or resource gain. The sentence arm covers the same six full menus as the earlier input rule, so do not repeat that old microcohort. Retain the ledger for offline audit, and qualify a fresh-source input/evaluation interface for complex tools before any new model work. `README.md`, `summary.json`, `next-step-decision.json` and `measurement-verification.json` provide the decision and complete evidence.

## Long-tool input research and saved-count audit, 2 November 2026

Researcher and independent verifier were consulted before execution. Pinned metadata shows the existing SentenceTransformer wrapper accepts256 tokens;48 is an application guard, while512 is an architectural positional capacity requiring a separate wrapper change. The simplest future candidate is faithful whole prose up to256 with the same weights/pooling/scorer and explicit overflow. No runtime, profile, request limit, model or SDK was changed.

After independent criteria, proposal review and exact code/manifest approval, a stdlib-only script tallied previously sealed counts at option budgets48/128/256. It reused unchanged prose and semantic verdicts, counted Python-length2048 characters independently, and retained all58/81/110/29/36 contract/matched-option/all-option/unmatched-option/menu denominators. Independent direct replay confirmed33/42/51 qualified definitions,40/53/70 matched occurrences and6/9/21 complete menus. All58 texts fit the unchanged character bound.049 remains fail and058 unresolved; five otherwise reviewed definitions exceed256. No tokenizer, encoder, requests, targets or model traces were loaded.

Weather138 and EcoIndex109 fit256, but this is input availability, not improved correctness. The same cached384-dimensional action vectors need no new model parameters; Router already caches them and still validates tokens on warm hits. Cold/load, first-menu, one-use/changed-menu, cache eviction, retained text/Python-object memory and activation costs remain unmeasured and must not be hidden behind warm timing. Chunk/field models, query extractors, shortlist hierarchies and512 are deferred pending evidence that the simple baseline cannot meet a preregistered requirement. Before any forward pass, independently qualify fresh-source semantics/menus and query authoring, source-family reservations, profile/threshold procedure, quantitative quality/resource gates and exact harness. Do not replay the inspected old microcohort as fresh evidence. Artifacts are in `research/long-tool-input-v1/`.

## Fresh256 actual phase-one model test, 2 November 2026

The original mixed fresh-source collection retained24operations/12menus from six pinned native API ecosystems. Independent source review verified115facts/263anchors and a single seven-fact correction. The first tokenizer-only audit found1short/7long/4unavailable menus; it failed the original two-short-family quota. That failure remains. A separately sealed post-source exploratory long-only protocol reused all seven unchanged long menus and one mechanism-only short menu before queries or scores. Two isolated complete-set reviewers and a third source-entailment/clone review qualified64provisional targets:16calibration,16development,24heldout,8mechanism. No source was rewritten for fit. All64request token checks passed.

One score-only phase1 was independently cleared, frozen in commit824a626 and executed once. Raw22,713,216-parameter MiniLM stayed float32 with native256 wrapper, request128/action256/character2048, no prefixes, head, query extractor or metadata score channel. A new profile identity binds protocol and exact calibration record; the cutoff is one nextafter above max8CALknown-none top scores. Development8supported/8known-none (oneRubyfamily) gave5/8forced ranking,0/8useful accepted,8/8supported refused,8/8known-none refused,0wrong accepted,0worker errors. Ranking and usefulness gates failed. Short compatibility passed8/8. No threshold retuning, training or runtime promotion occurred. Heldout24 was not decoded/scored by the model phase.

User-requested actual first-use diagnostics were prospectively approved on fixed calibration fixtures despite possible quality failure. Three fresh model-ready first requests were107.07/127.93/138.65ms; launch-to-first-response2.10–2.36s. First-use100ms gate failed.30-trial resident-model empty-cache p95 was12.77ms, cached6.73ms, one-changed18.51ms, all-changed21.92ms. Setup preparation and every first/cold trial remain recorded, with warm OS/filesystem cache disclosed. Checkpoint90,868,376bytes, plus profile90,868,840; peak worker RSS608,698,368bytes. No4/8-option,pressure/eviction or peak-device qualification is claimed. The strict quality/resource gates were not relaxed. Saved-score/timing/hash replay independently confirmed rejection in `research/fresh256-long-only-v1/execution-verification.json`.

Read-only error inspection finds output element/index, scalar/array and subset/full-shuffle mistakes. A known-unsupported decode request had calibrationtopcosine0.7589457, above every supported calibrationtopscore(max0.6648010), causing the fixed0.7589457317982206cutoff to reject all supported calibration/development cases. These findings concern capability distinctions and score separation, not merely input fit. No alternate threshold was searched. Preserve this failed run and the heldout reserve; design any further method or startup profiling experiment before another forward.
