# Actual 256-token test: rejected at development

One independently approved model run completed. **Longer faithful descriptions did not make the frozen matcher reliable.** No retraining, threshold rescue or runtime promotion followed. The 24 held-out requests remain unscored.

## Actual decision results

The fixed fresh cutoff was calibrated once from eight known-unsupported calibration requests, using the next float above their maximum top cosine. No development outcome selected it.

Development contains eight supported and eight known-unsupported requests from two Ruby menus in one source family. Two independent reviewers derived complete valid-option sets; a third verifier checked source entailment, uncertainty and clone caveats. Labels remain AI-reviewed provisional.

- Forced ranking: 5/8 supported requests correct, or 62.5%; required 8/8.
- Useful accepted answers: 0/8; required at least 7/8.
- Supported requests refused: 8/8.
- Unsupported requests refused: 8/8; unsupported accepted: 0/8.
- Wrong supported answers emitted: 0/8, because no answers were accepted.
- Correct action-or-refusal decisions: 8/16, all from unsupported requests.
- Input/worker errors: zero. Short-input compatibility passed all eight fixtures.

The three forced mistakes confuse an element with its index, a scalar element with an array, and a fixed-size sample with a full shuffle. In calibration, a request to decode a percent-encoded query component scored 0.7589457317982204 against encoding tools. That known-unsupported score exceeded every supported calibration top score (maximum 0.6648010073928304). The predeclared cutoff, 0.7589457317982206, consequently refused every supported calibration and development case. No alternative cutoff was searched or selected.

## Actual first-use and later-request timing

Fixed two-option calibration fixtures were measured on the recorded Apple M4/MPS float32 configuration. Request validation, option preparation, query encoding, all-option scoring and response serialization are included in handler timing. These are Python-handler measurements, not public HTTP latency. OS/filesystem caches may be warm even for fresh processes.

Across three fresh processes, the first request **after model loading** took 107.07, 127.93 and 138.65 ms. The fresh-first p95/max is 138.65 ms and misses the prospective 100 ms engineering gate. Process launch through first response took 2.10–2.36 seconds; launch-to-exit stayed below 30 seconds. These three observations are not a robust population percentile estimate.

After startup, 30 trials per condition gave:

- Empty menu cache, resident/warm model: p95 12.77 ms.
- Cached menu: p95 6.73 ms.
- One changed action: p95 18.51 ms.
- All actions changed: p95 21.92 ms.

Every measurement is retained, including first-forward costs and separately timed setup preparation. Cached performance does not rescue the missed fresh-first gate. These diagnostics do not qualify four/eight-option menus, cache pressure/eviction, device peak memory or all source definitions.

Checkpoint: 90,868,376 bytes; checkpoint plus fresh profile: 90,868,840 bytes. Encoder parameter payload: 90,852,864 bytes, with one calibrated policy cutoff accounted separately. Observed maximum worker process RSS: 608,698,368 bytes. The encoder remains the same 22,713,216-parameter model. Device memory fields are end snapshots, not peak-device measurements.

## Design and limits

The original mixed-source study failed its short-control quota. This separate design was explicitly sealed after source lengths were known, before requests or scores. All seven eligible long menus were retained with the original source-family reservations: two calibration, two development, three held-out. The sole short menu is mechanism-only, excluded from threshold fitting and long quality. All original 12 menus and 24 operations remain in availability accounting, including four unavailable menus.

The request author was separate from the source curator. Two independent reviewers agreed on all 64 complete sets; verifier review resolved caveats without changing requests and retained eight multiple-valid cases. Family blinding was partial because prose and source anchors can reveal native API identity. The balanced, tiny, correlated pilot is not a production or general decision-accuracy benchmark; new source collection does not establish pretraining novelty.

Phase one executed seven fresh worker jobs: calibration, development, short compatibility, calibration-cost diagnostics and three cold trials. Code, inputs, packages and model assets were frozen and independently cleared before the run. Calibration-only speed work was prospectively permitted even if quality failed. Held-out target bytes were hashed for freezing but were never decoded or scored by the phase-one model harness. No old protected evaluation was opened.

## Decision and evidence

Reject this candidate. Keep the original router and profiles. Read-only inspection of the saved three capability mistakes and score overlap is the next bounded investigation; any new method, cost optimization or forward experiment needs its own approved plan. Do not retune this failed pilot or open held-out evaluation.

`execution-verification.json` independently reproduces cutoff, complete-valid-set counts, refusals, timing quantiles, memory/size arithmetic, job scope and frozen hashes without rerunning a model. `execution/` preserves the actual worker jobs, outputs, clocks, profile, logs summary and report. `saved-output-analysis.json` records descriptive findings only. No improvement or competitive model ranking is claimed.
