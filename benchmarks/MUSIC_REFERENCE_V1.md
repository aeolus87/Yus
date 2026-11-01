# Focused music diagnosis: three reference-sensitive failures, one broader duration confusion

The fixed diagnostic distinguishes two patterns in the four rejected music positives. Three queries pass with16/18existing music references. The duration query passes with only2/18 and ranks a timer reference highest. This explains dependence on reference choice within this bank, but **does not repair or requalify the teacher**.

## What the saved results established first

The researcher and verifier independently audited the source-bound47-row music cohort:18references,14calibration anchors and15test anchors, not only the four failures. The researcher inspected all47texts; the verifier audited cohort/counts/scores throughout and inspected the test/reference texts, without claiming semantic review of every calibration utterance. Music calibration retains13/14, test11/15. Test-positive median2.30373 exceeds calibration median−.39247, so a simple global downward score shift is not established.

Three rejected positives have one directional score passing and one failing at the old cutoff; the fourth fails both. The music root spans multiple metadata facets, and many cross-facet positives pass. Neither “different facet” nor “bad reference” nor “wrong order” alone was established as the cause. A typo appears in one reference, but typo causality was not isolated.

The locked semantic review already identifies the duration-versus-performer positive as different_action under the provisional operational rubric despite same corpus root. The root/action gap remains a task-definition issue, not established source annotation corruption. [Researcher diagnosis](../research/YUS_MUSIC_FAILURE_RESEARCH.md), [independent challenge](../research/YUS_MUSIC_FAILURE_CHALLENGE.md), [source-bound saved diagnosis](results/music-reference-v1-saved-diagnosis.json).

## One complete fixed-bank test

After both reviews, code/brief/source/grid/token hashes were committed as **d71ceaa** before any new teacher forward. One evaluation scored all15music held queries against all205held references in the same fold:18music and187other-root references. Reference-root counts are40CREATE_REMINDER,40CREATE_TIMER,27GET_EMPLOYER,40GET_REMINDER,18GET_TRACK_INFO_MUSIC and40GET_WEATHER.

Same fold1teacher weights, raw sentence-pair input, both-order raw-logit average, tokenizer and fixed cutoff **−3.635312557220459**. No training, new checkpoint, changed threshold, facet bins, selected replacement references or original outcome replacement. All3,075pairs and6,150directional scores were retained.

All45original positive/random/hard music cells reproduce exactly, in both directions and their means: maximum error0, below the predeclared1e-4tolerance. Thus the new grid agrees with the failed experiment on its original cells.

![Fixed-bank accepted-reference counts](results/music-reference-v1-results.png)

## Three failures strongly depend on the selected reference

- `mtop-en-train-00265`:16/18music references pass,28/187other-root references pass. Original selected positive is near the bottom of the music distribution: midrank percentile.08333.
- `mtop-en-train-03038`:16/18music references pass,65/187other-root references pass. Original positive percentile.08333.
- `mtop-en-eval-00632`:16/18music references pass,36/187other-root references pass. Original positive percentile.02778, the lowest score with tie half-credit.

For these queries, the rejection was not invariant across the existing same-root bank. The original hash-selected references matter. This does not establish why particular wording, facet, context or direction produces that dependence. Their top-scoring reference across the whole205bank is music in each case.

## Duration is a different failure pattern

`mtop-en-train-14051`, the duration-information query, passes only **2/18music references**, but **39/40timer-creation references**. Music median score is **−6.37586**, versus timer median **+6.37829**. Its highest-scoring reference belongs to CREATE_TIMER. Across all other roots44/187references pass.

The original positive reference is already high within this weak music row: midrank percentile.86111. Thus replacing an unusually bad selected positive is not a sufficient account of this case. It is broadly weak across this music bank, though not strictly a row-wide failure because two music references still pass.

This supports an **operation-versus-temporal-content confusion hypothesis** for further investigation, not a proven causal account. The music bank lacks explicit duration references; request wording, reference coverage, relevance pretraining and adaptation can all contribute. No facet-conditioned statistics or causal ablation was run.

## Why accepting the best reference is not a fix

All four original failures have at least one passing music reference. Selecting that reference uses the query's gold root, so this is **oracle coverage**, not a deployable selection procedure.

Competing matches remain:

- All15queries accept at least one wrong-root reference.
- **487/2,805other-root pairs** pass the old cutoff, alongside243/270music pairs.
- Six queries have both passing and failing music references; nine pass all18.
- Top1reference is music for14/15queries and timer creation for the duration query. This is a descriptive result on fifteen music-only queries and an unequal six-root bank, not full-task accuracy or a qualified routing rule.

Different bank sizes affect maxima, and many-reference aggregation changes error behavior. Neither oracle coverage nor top1results override the failed original protection rule or the fourteen unresolved semantic-review flags. Both remain intact. Per-query/root counts, score distributions, directional gaps/cutoff disagreements and percentile conventions are preserved in the [summary](results/music-reference-v1-summary.json). [Full source-bound grid](results/music-reference-v1-grid.json).

## Verification, cost and limits

**67software tests pass.** Before scoring, the isolated verifier reconstructed the15×205plan and45original-cell mapping and checked both-order inputs, frozen cutoff, tie rules, budget and no-retry guards. After scoring it independently tokenized canonical raw pairs and replayed all **6,150directional logits and3,075means exactly** using direct strict-loaded model inference on the same MPS host. All15query summaries,90per-reference-root summaries, midranks, ties, directional counts and source/hash/replay checks match. No independent teacher retraining, human validation or hardware-independent replication is claimed. The researcher separately agrees with the two-pattern interpretation and rejects promotion. [Reviews](music-reference-v1-independent-reviews.json).

Recorded root active forward time is **3.469160seconds**, excluding loading, tokenization, I/O, tests, independent replay, reviews and reporting. It is diagnostic batched forward time, not serving latency or total effort. No budget overrun/failure marker occurred.

The cohort remains15already-inspected queries and one fixed205reference bank. Correlated pair expansion creates no new independent users or fresh confirmation. All rows stay inside the prior1,539fitting partition. The earlier task's separate calibration/development/OOD partitions were not accessed by this diagnostic; protected-final requests remain unopened. Data derives from [MTOP](https://dl.fbaipublicfiles.com/mtop/mtop.zip), CC BY-SA4.0, under the source exclusions in [layer support v1](LAYER_SUPPORT_V1.md). Text hashes use the repository JSON-string digest convention; raw text stays local.

## Decision and focused next proposal

Close this diagnostic without a new gate, threshold, reference-selection policy, teacher extension or student training. It provides a concrete target: reference dependence for three cases, and a strong duration-versus-timer confusion for the fourth, with competing-root acceptance still present.

If further work is authorized, the next bounded proposal is a small **operation-versus-topic contrast audit**. Freeze an explicit target rubric and controlled contrasts that separate asking for duration information from creating a timer, while varying topic and wording. Inspect target ambiguity before scores, keep the teacher fixed and count both successes and false matches. This would test the remaining hypothesis; it is not an implemented fix or a promise of restored accuracy. No broad paper search was needed for this diagnosis.

[Frozen brief](MUSIC_REFERENCE_V1_BRIEF.md), [freeze](models/music-reference-v1-freeze.json), [implementation](../src/yus/music_reference.py).
