# Layer support v1: development-only representation diagnostic

Question: do early contextual blocks retain support/rejection information that block6 loses? This is a new root-intent transfer task, not a remeasurement of the old synthetic classifier or a compression study. No encoder updates and no final scoring. Final-layer classification still requires all six blocks.

## Source and separation

Official English MTOP archive https://dl.fbaipublicfiles.com/mtop/mtop.zip, SHA2560c086500aed2ed48d3df383c91664b152e4a46e2adef6a635fa16d508ebaec0b. Archive license CC BY-SA4.0; author README defines8TSVcolumns, column2top-level intent and column4utterance. Convert semantic-parsing data into root-intent classification. Only utterance plus the fixed neutral instruction enters the encoder; slots/domain/parse/labels are never features. Public pretraining exposure is unknown.

Pool officialtrain+eval as development source. Entire officialtest remains unencoded/unscored. Canonical NFKC/casefold/whitespace groups with conflicting root labels are quarantined. Uniformly exclude historical exact texts from prior BANK/CLINC/HWU/diagnostic data and used Bitext rows. Any text shared with officialtest is reserved there and removed from development. Collapse each remaining canonical group to smallest source id; conservatively union its parse intents.

Eligibility: at least60canonical development-source requests per root label, determined without model outcomes. Sort eligible labels by SHA256(`yus-layer-support-v1|intent|`+label). Firstceil25% are final-unknown, nextceil25% are development-unknown, remaining labels supported. Roundrobin development unknown labels into3groups. Ineligible root labels are unused, not extra unknown examples. No salt/label reallocation after preflight.

Known rows containing any development-unknown or final-unknown intent anywhere in the parse are excluded. Development-unknown rows containing final-unknown or another development group's intents anywhere are excluded. Thus reserved root labels cannot leak through supervised nested examples, and final-unknown labels do not influence layer selection even as nested annotations.

For each known intent, sort rows by SHA256(`yus-layer-support-v1|row|`+canonicaltext). Firstfloor60% fitting, nextfloor20% calibration, remainder development-ID. Cap fitting at the first100groups per label. Each development-unknown label uses up to100same-hash-ordered rows. No cap is chosen using scores. All group memberships/counts are recorded before inference.

Preflight: >=33eligible labels; >=8unknown labels in each withheld set; all3development groups >=3labels and100rows; known fitting>=20/calibration>=8/development-ID>=8 per class; >=200pooled calibration. Stop on failure, no repairs. Actual data-only preflight:38eligible,18known, development groups4/3/3,10finalunknown; fit1,539/cal1,940/dev-ID1,965/dev-OOD848.

## Fixed encoders, heads and gates

Primary: original pinned all-MiniLM-L6-v2, revision1110a243fdf4706b3f48f1d95db1a4f5529b4d41. Secondary: all three fixed Bitext projected-hybrid checkpoints, seeds87/137/2026. Never select a secondary model/seed from MTOP outcomes. Original alone chooses a layer; secondary transfer outcomes cannot rescue primary failure.

Exactly blocks1/3/6, not token embedding layer0 or sentence-transformer normalization output. Same input formatting as prior neutral projector task, max256tokens, attention-mask mean including instruction/special tokens, batch64. Capture hidden states from one six-block backbone call. Check block6 pooling against the existing serving raw-forward on a fitting batch to1e-5. Log token truncation without changing cap. No reserved requests are tokenized or encoded.

One known fitting-only raw-block6 LogisticRegression(C=1,max_iter=5000) head per encoder. Stop on nonconvergence or class-order mismatch, no C search or fallback. No earlier-layer classifier. All three gates use these identical classifier predictions.

Each gate: max normalized cosine to the same capped fitting requests at its own block. Independently calibrate lower5% score quantile (`method=lower`), accept >=cutoff, on the same separate known calibration rows. No whitening, score fusion, margin or layer mixing. Seal heads and thresholds before computing development gate outcomes. All fitting/calibration/development arrays and raw source rows hash-bound.

## Selection and uncertainty

Only the original encoder's development results select a candidate. Let useful be fraction of supported requests correctly classified and accepted; OODmacro is the unweighted mean of false acceptance over development unknown intents. An early block qualifies only if useful>=block6, **block6OODmacro−earlyOODmacro>=.02** (point reduction, not confidence-bound requirement), at least2of3unknown groups have lower macro acceptance, and no group's macro acceptance increases by>.01. Rank qualifying layers by lowest overall OODmacro, exacttiesfavorblock3. If none qualifies selectblock6 and record null result.

Report every block/encoder outcome, per-intent and per-group values, accepted mistakes and supported coverage. Two thousand paired class-stratified canonical-case bootstrap draws seed20261115; one canonical request per row. Two thousand paired intent-cluster draws seed20261117 for macro-OOD effects. Intervals are conditional on these encoders, fitted heads, source and calibration cutoffs, not post-selection confirmation. One thousand paired calibration-row resamples seed20261116, refit thresholds only, not representations/heads; report conditional useful/macro-OOD effect percentiles. No classwise threshold tuning.

Stop after development selection regardless of result. Preserve officialtest and final-unknown requests without feature extraction/scoring or visualization. No promotion, new encoder training, truncation, speedup claim or final benchmark claim. If a layer qualifies, it merely motivates a separate sealed confirmation study; full serving overhead would need measurement. Earlier representations need storage and do not save encoder depth while classification uses block6.

Independent verifier audits data/feature/head/calibration seals before outcomes and replays final development metrics. Researcher interprets independently. Same host/filesystem, separate conversational contexts; no independent retraining. Raw MTOP text and feature arrays stay local. Adaptation/source attribution and license information accompany manifests; no raw corpus is pushed.
