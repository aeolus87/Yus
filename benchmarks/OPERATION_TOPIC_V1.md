# Operation/topic v1: a music-duration weakness, not a general asking-versus-doing failure

The fixed teacher selects the intended class for **26/36authored requests**. It gets12/12existing-timer requests and12/12timer-creation requests right, but only **2/12song-duration requests**. Five music requests select timer remaining time and five select timer creation. This reproduces a specific distinction problem in the controlled audit, not a general inability to distinguish information requests from commands.

No training, threshold adjustment, new reference selection or promotion occurred. This is a synthetic stress audit under an authored contract, **not Yus's natural-user accuracy, a new rejection gate or a passed teacher qualification**.

## Frozen contract and example construction

Targets are: retrieve the total duration of a song; retrieve time remaining on an existing timer; create a new timer. Background context does not itself request an operation. Creating a new timer alongside an existing one is explicitly permitted by this audit contract. These target definitions are narrower than broad music metadata root equality; they do not relabel MTOP or establish production capability semantics.

There are36queries from2speech forms×3wording/numerical frames×2context conditions×3operations, plus six fixed references, two per class. The common numerical-background sentence occurs in every query. Context-on adds the identical music-and-running-timer prefix, retaining the request body and target. The18matched pairs therefore test this **combined** context/length change, not music alone.

Wording and numerical value change jointly across frames. Speech-form changes wording, not just punctuation. Creation references specify five/three minutes while queries use two/seven/nine; matching must also tolerate argument differences. Information references do not specify numerical durations. These remaining couplings prevent causal isolation of one word, number or operation feature.

A fresh fork-none reviewer saw only the contract and42opaque texts, without intended labels, query/reference roles, factor metadata or outcomes. All42labels match the intended contract labels; no unclear case or draft revision. Researcher/verifier independently checked the authored requests before scoring. This supports clarity under the artificial contract, not human gold or real-world task validity. The exact [dataset](challenges/operation-topic-v1.json), [review](operation-topic-v1-label-review.json) and [packet/protocol](operation-topic-v1-review-protocol.json) are preserved.

## Fixed scoring, no rescue search

Freeze/code/data/review seals committed **1a3f626** before model scoring. Same fold1adapted teacher and both-direction raw-logit average as prior diagnostics. One evaluation scores216authored pairs/432directional inputs plus45original music replay controls/90directionals:261pairs/522directional inputs total. No input truncation; maximum49tokens.

Class score is the mean of its two fixed reference pair scores. Argmax chooses among music_duration,timer_remaining,timer_create in that fixed tie order. This is a forced-choice diagnostic rule, not a calibrated request accept/reject policy. The original cutoff **−3.635312557220459** is applied only to individual pairs, never class means. No reference, aggregation, threshold or wording is selected after outcomes.

The45original controls reproduce their parent means and both-order scores within **9.5367431640625e−7**, below the predeclared1e−4tolerance. The small numerical difference is consistent with changed batch padding, but that cause was not isolated; it is preserved rather than called exact parent replay.

![Authored query confusion and context counts](results/operation-topic-v1-results.png)

## What repeated, and what did not

- Music-duration target:2music,5timer-remaining,5timer-creation selections out of12.
- Existing-timer remaining target:12correct out of12.
- New-timer creation target:12correct out of12.

The preregistered information→creation confusion appears in wording/numerical frames1and2; all five instances are music requests. Music→timer-remaining confusion appears in frames0and2. Both meet the descriptive “at least two frames” repetition rule. Creation→information confusion is absent. These are designed-example patterns, not statistical significance or a prevalence estimate.

Thus a blanket “the teacher confuses asking with doing” explanation is too broad: it distinguishes timer information from timer creation throughout this authored set. Its difficulty is concentrated on song-duration requests relative to these timer references. The comparison does not separate domain knowledge, numerical background, reference wording, adaptation exposure or other learned correlations.

Question-form queries yield14/18intended selections; imperative-form12/18. All six imperative music queries are wrong; two of six question-form music queries are right. Joint wording/numeral frames yield8/12,9/12and9/12. The templates are repetitive and dependent, so no population interval or independent-user claim is attached.

## Context has mixed effects here

Plain and context-on conditions both yield **13/18**intended selections. Two of eighteen matched predictions change, both music cases:

- question frame1: timer creation→music duration, wrong→right; target margin increases.66723.
- question frame2: music duration→timer remaining, right→wrong; target margin decreases1.36140.

The equal aggregate counts conceal opposite changes. This does not support a uniformly harmful context effect, nor prove context is irrelevant. The prefix adds two topic cues and length simultaneously. All18paired score-margin differences remain in the [summary](results/operation-topic-v1-summary.json).

## The inherited pair cutoff is nonselective on this set

Every authored pair mean passes the original cutoff: **72/72same-class pairs and144/144different-class pairs**. A ranking can still select the correct class when all references pass the cutoff; the two readouts answer different questions. No class-mean acceptance gate or new calibration is claimed.

This is an observed failure of that inherited threshold on these authored contrasts. It does not establish a new real-world OOD error rate, justify changing the old cutoff, or override the failed teacher qualification. The previous fourteen unresolved semantic flags remain intact despite this audit's clearer narrow contract.

## Verification, exposure and cost

**71software tests pass.** The pre-forward verifier independently checked source bindings, all522tokenized inputs, first-draft identity, exact factorial/context coverage and42reviewed labels. Packet-ID coverage and ongoing contract-integrity guards are included.

After scoring, independent canonical-text tokenization and direct strict-loaded model inference reproduced all **522directional logits and261means exactly on the same MPS host**. All36class-score vectors, margins, argmax/ties, confusion counts,72/144pair acceptance,12family/factor summaries,18matched contrasts and named flags match. Original-control comparison separately retains its nonzero tolerance-bounded difference from the historical parent run. No independent training trajectory or hardware-independent replication is claimed. [Reviews](operation-topic-v1-independent-reviews.json).

GET_TIMER was present during fold1adaptation, while GET_TRACK_INFO_MUSIC and CREATE_TIMER were withheld. This asymmetric exposure is a major confound; these are not three equivalent unseen classes. Two authored references per class, narrow duration-oriented wording and a common numerical sentence also limit transfer of the findings to natural requests or the old broad music root.

Recorded root active forward time is **1.043493seconds** over522directional inputs. This excludes loading, tokenization, artifact I/O, reviews, tests, independent replay, reporting and human/AI effort. It is not serving latency or a speedup. No budget/failure marker occurred.

The36queries are authored, not sampled users. Twelve triplet families and18matched pairs remain highly templated/dependent. Protected-final requests remain unopened; the earlier task's separate calibration/development/OOD partitions were not accessed by this audit. Replay controls stay inside the permitted fitting pool. Model/tokenizer provenance remains the [teacher qualification](TEACHER_QUALIFICATION_V1.md); source replay data derives from MTOP, CC BY-SA4.0.

## Decision

Close the audit without tuning, another reference set or student training. It gives a specific, repeated counterexample pattern: song-duration information is frequently ranked as timer state or creation even when the requested operation is explicit. It also shows that a broad asking/command diagnosis and a simple “background context makes it worse” explanation would be inaccurate here.

A later controlled training proposal should target requested operation and object/topic distinctions with independently reviewed, varied labels, preserve broader supported-intent quality, and evaluate on newly frozen wordings. It must not treat this teacher's mistakes as supervision, reuse these36cases as fresh confirmation, or silently relax the original qualification criteria. No such training is implemented here, and no broad paper search was needed.

[Frozen brief](OPERATION_TOPIC_V1_BRIEF.md), [freeze](models/operation-topic-v1-freeze.json), [all scores](results/operation-topic-v1-scores.json), [code](../src/yus/operation_topic.py).
