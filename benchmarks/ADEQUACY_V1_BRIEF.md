# Adequacy v1: issue, target and frozen procedure

## Issue and scope

Prior compression and token-matching recipes regressed, but no adequate full-depth end-to-end classification control established the training ceiling. Test optimization duration and training objective at fixed deployed architecture before more architectural claims. This is two task-specific English intent classifiers, not a supplied-choice general reasoning model.

The isolated researcher recommends adequate training and raw-logit CE controls. The isolated verifier requires source-bound partitions, explicit selection, an overfit smoke test and sealed final evaluation. They are independent reasoning contexts sharing the local machine/filesystem, not security-separated hosts. Root implements; the researcher does not grade its own recommendation.

## Data and separation

BANKING77 uses only its original pinned training CSV. Canonicalization is Unicode NFKC, casefold and whitespace collapse. Conflicting-label canonical groups are quarantined. The first 64 bits of SHA256(`yus-adequacy-v1|` + canonical text), divided by 2^64, assign groups to fitting [0,.60), selection [.60,.75), calibration [.75,.85), lockbox [.85,1). No label-based repairs. All compared arms start from the original pretrained reader, excluding the new lockbox. Historical fine-tuned models are ineligible comparators. This is procedurally held out for these new fits; historical public-data exposure is explicitly acknowledged.

CLINC150 uses authors' `data_full.json` at commit `828f8093932c8fe6ca7936c3d2e52903b1c523de`, CC BY 3.0. Fit is the official in-scope train set after removing exact canonical overlaps with validation or either test set. Official validation groups are divided into selection/calibration by the same hash at .5; validation overlaps with either test are removed first. Official in-scope and OOS tests are lockboxes. OOS training and validation are unused, and there is no OOS class in the classifier. No OOS labels tune a threshold.

Data preparation may read source rows for schema, immutable manifests and exact-text exclusion, but prints only aggregate integrity counts. Training opens only fit and selection files; calibration opens after training choices are frozen; final labels open only after every task/arm/seed choice and calibration rule is sealed. This is procedural separation, not an access-control barrier. Source/model pretraining exposure and paraphrase independence are unknown. Near-duplicate cross-split audit counts are recorded, not repaired after results.

Source hashes, IDs, text/group hashes and partition counts are committed before training. BANKING counts: fit 5,959; selection 1,483; calibration 1,034; lockbox 1,527. CLINC counts: fit 14,995; selection 1,450; calibration 1,550; in-scope lockbox 4,500; OOS lockbox 1,000. Coverage checks require all known classes in each in-scope partition. Five CLINC training rows overlap held-out text and are excluded; no conflicting fitting groups were found.

## Matched objectives and optimization

Use the pinned six-layer `all-MiniLM-L6-v2`, revision `1110a243fdf4706b3f48f1d95db1a4f5529b4d41`, float32, 256-token limit. Mean pool unnormalized token embeddings over the attention mask, including instruction and special tokens, matching the original reader's pooling convention. BANKING keeps the original banking instruction. CLINC uses the same instruction without the word banking. Freeze these formats across arms.

- SupCon: normalized pooled vectors, correctly masked same-label positives, temperature .1.
- CE: raw pooled vectors through an unconstrained linear classifier; ordinary cross-entropy on raw logits, no softmax or feature normalization in this branch.
- Hybrid: CE + .1 times SupCon. The weight is fixed, not tuned.

The temporary CE/hybrid head starts from the same fitting-only raw-feature logistic fit with C=1. No selection labels initialize it. Head learning rate .001, no head weight decay. Reader AdamW weight decay .01; constant encoder LR selected as below, no scheduler. Shared global gradient clipping at 1. Record CE, contrastive and total loss, native-head training accuracy and pre-clipping gradient norms. SupCon's unused temporary head is not optimized.

Use 32-message batches: 16 distinct classes, two fitting messages each; random balanced sampling with replacement, no mining or augmentation. Seeds pair sampled examples across arms. Equal steps match message exposure, not compute. Model/dropout seed is reset at training start. Cached tokenization removes repeated preprocessing from the optimization loop.

Primary deployed models all use the same raw-feature logistic probe, C grid [.1,1,10,100] selected on selection accuracy, ties favor smaller C. Fit probes only on fitting vectors. Native CE/hybrid heads are secondary, never an extra lockbox-selected choice. All models retain one six-layer reader plus one linear head, whose class count differs by task.

Warm heads and probes have a fixed 5,000-iteration cap. Preserve warnings and iteration counts. Exclude nonconverged probe candidates from selection; if all fail, block that run. A nonconverged warm head blocks the smoke/panel. The MPS optimizer uses its supported fused AdamW implementation for all arms. The smoke gate records encoder-only gradients independently of head gradients.

## Budget and selection

Screen each task/objective with pilot seed 7, learning rates [.00002,.00005], 400 steps each. Select LR by common-probe selection accuracy, ties favor lower LR. Pilot seed is not a reported final seed. Preserve failures and do not substitute a test score. Main paired seeds are [87,137,2026], all run to 1,600 steps, saving checkpoints at [200,400,800,1600]. Each task/objective selects one common step across seeds by mean common-probe selection accuracy, ties favor earlier step. Per-checkpoint probe C follows the fixed grid rule. Checkpoint and screen choices never use calibration or lockbox scores.

Select CE or hybrid as challenger using BANKING's mean selection score at its selected step, ties favor CE. Apply that objective to CLINC using CLINC's independently selection-chosen LR/step; this is recurrence across tasks, not zero-tuning transfer. SupCon is the comparator. Freeze all arm choices and head/weight hashes before calibration. Freeze all calibration results before final evaluation. Evaluate all three selected arms, all seeds. Fixed 200-versus-1600 endpoints are additional preregistered adequacy diagnostics for every objective; other checkpoint lockbox scores are not requested.

The frozen-encoder baseline and every evaluated fixed endpoint receive the same calibration-only 95%-retention rule and final ID/OOS metrics. Native CE/hybrid heads share their encoder's rejection detector. Latency and fresh-process memory comparisons apply only to selected SupCon and the preselected challenger, not to endpoints or lexical models. No final metric chooses a checkpoint, scorer or objective.

Total cap: 4,800 screen updates plus 28,800 main updates, 33,600 total, excluding the declared 40-step-per-CE/hybrid smoke tests. Probe fits add computation but no encoder updates. A timed first pilot provides a local extrapolation; no paid API or cloud is involved. The run remains a bounded search, not proof of convergence or global optimization.

Before the panel, CE and hybrid must fit the same small fitting-only 8-class-by-2-example batch in 40 updates, with finite nonzero encoder gradients, final native accuracy at least 95%, and decreasing CE (or initial CE below .02). A smoke failure blocks scientific negative conclusions until implementation is corrected and documented. These smoke weights never initialize an experiment.

## Baselines, calibration and final evidence

Include original frozen MiniLM plus the same selection-tuned logistic probe, and fitting-only word/character TF-IDF plus LinearSVC C [.1,1,10] selected on selection accuracy. The lexical model is an accuracy control; do not fabricate an OOD detector for it. Serialize safe numeric arrays and vectorizer state rather than loading untrusted pickles.

For each classification-selected neural checkpoint, nearest-fitting-example cosine rejection is calibrated on the separate in-scope calibration partition: lower .05 quantile using `method=lower`. Report supported acceptance, correct-and-accepted fraction and unsupported false acceptance separately. Never use OOS lockbox labels or the old authored cases to choose thresholds or models.

Primary effect is selected challenger minus selected SupCon on BANKING lockbox: at least +.0075 absolute mean accuracy, all three seed differences positive and a class-stratified canonical-group paired bootstrap 95% interval above zero. Use 2,000 resamples, seed 20261101, retain all three seeds per sampled group. This interval describes case sampling conditional on three seeds, not a precise training-randomness distribution. Report seed spread separately. CLINC corroborates; its mean must not regress by more than .005. An interval including zero limits cross-task claims. Further arm/native-head/endpoint comparisons are exploratory and do not receive a confirmatory multiplicity claim. No retuning after lockboxes open.

Before calling a useful upgrade, require no loss in correctly accepted supported fraction, no increase in CLINC OOS false acceptance beyond .02 absolute, same encoder/head parameter shape within task and matched warmed latency ratio at most 1.05. Latency is local, not production equivalence: three randomized paired sessions on fixed calibration requests, randomized model/request order, ten warmups, batch one. Fresh-process memory snapshots record RSS high-water and MPS views separately; do not add overlapping measurements or label an MPS snapshot peak GPU memory.

Final artifacts must include source-bound per-case IDs/gold/text hashes, all-class scores, calibration scores and provenance, checkpoint/head hashes, full coverage and failures. Reconstruct saved models and replay all evaluated cohorts and numeric scores within declared tolerance (absolute 1e-4 logits, 1e-5 cosine). Independently audit these before conclusions. No default CLI or historical checkpoint promotion is part of this run.

Attribution: BANKING77, Casanueva et al., PolyAI task-specific-datasets (CC BY 4.0); CLINC150, Larson et al. 2019, [authors' repository](https://github.com/clinc/oos-eval) (CC BY 3.0). Public pretraining contamination is not certified absent.
