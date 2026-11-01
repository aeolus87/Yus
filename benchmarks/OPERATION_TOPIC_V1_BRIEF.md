# Operation/topic v1: fixed synthetic stress audit

User-authorized next diagnostic after the reference grid. No training, threshold/reference/model selection, student fitting, natural-user accuracy claim or restored qualification. The fixed fold1teacher remains unqualified.

## Explicit authored target

Three classes: music_duration retrieves the song's **total** duration; timer_remaining retrieves time left on an **existing/running** timer; timer_create creates a **new** timer for a specified duration. These map to known corpus roots for context only, not new MTOP labels or a validated production contract. Background sentences do not themselves request actions. A new timer can be additional to an already-running one under this authored contract.

The exact36queries and6references are in `challenges/operation-topic-v1.json`, identical to the preserved first draft. Factor matrix:2speech forms×3wording/numerical frames×2context conditions×3operations. Twelve triplet families and18matched context pairs, not36independent natural users. Every class includes question and imperative wording. A common numerical-background sentence occurs in every query. Context-on adds the **identical prefix** about music playing and an existing timer running in each class; this jointly changes two topic cues and length, not music alone. Context-on/off bodies and intended operations stay fixed.

Wording and numerical values are coupled in the three frames; “speech form” changes more than punctuation. Creation references use five/three minutes, while creation queries use two/seven/nine; this deliberately also tests argument-value invariance. Information references omit numerical durations. Perfect noun/action/length/number orthogonality is not claimed. No post-score edits or new factor bins.

Two fixed references per class, one question-form and one imperative-form, with explicit operation and no vague context-only reference. They are authored before scores, not chosen from model-ranked alternatives. Narrow duration references add coverage absent from the original music bank; success here would not repair its prior broad-root result.

## Prescore review and seals

Preserve draft-v1, narrow contract, blind packet/mapping and fresh reviewer output. A fresh fork-none reviewer sees only contract and42opaque texts, not intended labels, roles/factors, prior reports or model scores. Independently assign one of three classes or unclear, confidence and short reason. Root joins expected labels only after review completion. Any disagreement/unclear blocks scoring; no dropping uncertain items after outputs. Researcher/verifier independently inspect target/design before scoring. These are provisional AI checks, not human gold.

Freeze full dataset, contract, first-draft identity, reviewer hashes/alignment, pair order, six reference order, class order and2direction token arrays in git before any new forward. No draft revisions are anticipated; if required, preserve prior versions and rerun review before a new freeze.

## Scoring and readouts

Same pinned teacher initialization/adapted fold1weights, tokenizer and raw sentence-pair format as teacher qualification. No instruction or class strings in input. Both-order mean raw logit, max128 with no truncation allowed.36×6=216authored pairs,432directional logits. Also score45original music pairs as immutable replay controls (90directionals):261pairs/522directionals total. Require every original mean and both directional scores to replay within1e-4before interpreting; preserve arrays/failure marker on mismatch, no retry.

Class score is the **mean of its two reference pair scores**. Argmax over the fixed class order music_duration,timer_remaining,timer_create; first class breaks exact ties. This is a diagnostic forced choice, not a new request gate. Original fold1cutoff−3.635312557220459 is applied **only to individual pairs**, with higher>=accepted. Never apply it to class means or recalibrate on this authored set.

Report all216pair scores,432directional scores,36three-class score vectors/margins/predictions,3×3confusion, perclass/family/form/frame/context counts,72same-class and144different-class pair acceptances, directional gaps and cutoff disagreements. Eighteen matched prefix-on/off comparisons report prediction changes and target-margin differences. Frames jointly change wording/numerical value; context jointly changes cues/length. No population confidence interval, template bootstrap or claim of independent examples.

Predeclared descriptive confusion flags: information request→timer creation; music-duration→timer remaining; timer creation→information class. Call a pattern repeated only if it appears in at least two distinct wording/numerical frames. Separate domain/object confusion from querying-versus-creating confusion. These flags are diagnostic, not qualification criteria or significance tests. Absence of a flag does not establish general robustness; presence does not identify the cause.

Major exposure confound: fold1trained on GET_TIMER, but withheld GET_TRACK_INFO_MUSIC and CREATE_TIMER. Its class performance is not a neutral comparison of unseen categories. Repetitive authored phrasing and operation-specific references make this easier/different from natural corpus pairs. Keep the original failure and fourteen unresolved semantic flags intact.

## Budget and stop

One evaluation. Active model-forward budget120seconds enforced per batch, excluding loading/tokenization/I/O/reviews/tests/audits/reporting. No paid service or external machine. Every source control remains in the permitted fitting partition; no original development/OOD or protected-final access. Independently replay outputs and all summaries. Stop after this audit without fitting, threshold changes, alternative references/wordings or promotion, whatever the result.
