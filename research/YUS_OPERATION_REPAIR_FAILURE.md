# Operation repair: execution failure, not efficacy evidence

1 November 2026. Independent research interpretation of the reported runtime failure; no model execution, evaluation, source-data change or frozen-proposal edit was performed for this note.

The replay-only continuation completed its200updates in9.448seconds. The mixed repair arm failed when `np.stack` attempted to combine token rows from independently padded authored and old-replay archives whose sequence widths differed. This is an input-batching incompatibility. It does not establish failure of the explicit-operation training target, teacher capacity, optimization recipe or preservation hypothesis. There is no completed matched comparison and no efficacy result. The reported control runtime is not total experiment effort or serving latency.

The frozen stop/no-retry rule applies. Preserve the original freeze, failure record, completed control checkpoint/training history and any partial repair state. Do not silently resume, overwrite, discard the failed run or label the repaired code as the same completed experiment. No evaluation scores have reportedly been opened; maintain that boundary.

## A possible separately authorized version

A new version can defensibly retain the exact data, targets, pair sampling, initialization, learning rate, updates, controls, thresholds and decision criteria. The necessary change is mechanical batching: establish one consistent sequence width with padding token IDs, zero attention masks for added positions and valid segment IDs. Preserve all non-padding token IDs, attended positions, truncation policy and pair order. The fix must not alter requested examples, consume sampling RNG differently or omit an example that triggered the failure.

Before a new freeze, verify without neural inference that old/authored rows can be collated in both orders and that padded/attended token content is invariant; exercise the actual mixed sampler/collator path and shape/type/mask checks. Record the code delta and bind the unchanged authored data, review seals and source hashes. The new protocol should explicitly supersede execution of the failed version while preserving its artifacts. Changing padding is an implementation correction; floating-point differences across batch shapes remain possible and should not be described as bitwise-equivalent training.

For the cleanest bounded comparison, restart both prescribed arms from the same original fold1 teacher under the corrected code, with the same fixed seeds and budget, after explicit authorization and a new freeze. Reuse of the completed control would be a separate provenance decision requiring an explicit prescore rule, not an automatic shortcut. Do not use its training loss or completion speed to choose settings. No evaluation preview, semantic-target revision, extra epoch, learning-rate change or retry menu is warranted.

If the new version also encounters runtime/numerical failure, follow its sealed stop rule. Successful execution would only make the planned efficacy comparison possible; it would not itself support repair, distillation or deployment.

No commit was made.
