# Music reference v1: fixed retrospective diagnostic, not a teacher repair

Authorized focused next move after the failed teacher qualification. Saved results establish four rejected positives among fifteen music queries, three with straddling directional scores and one failing both orders. That is not a proven mechanism. Both isolated reviewers recommend a reference-dependence test. No broad paper search, training, new threshold, checkpoint, student or promotion.

## Frozen question and grid

Question: do the existing music failures persist across the existing reference bank, or depend on the selected pair? Evaluate all fifteen music held test anchors from parent fold1 against **all205fold1held references**: eighteen music and187other-root references, six roots total. This gives3,075pairs/6,150directional inputs. Same raw texts, frozen fold1 adapted teacher, tokenizer, max128/eager/MPS/both-order mean and original cutoff. No root names in model input.

Query order is the parent's music-positive-row order. Columns ascend original fitting index; ties for maximum take the first column. Freeze the complete grid, source/weight/parent outcome hashes, six reference-root counts and exact mappings for all45original music positive/random/hard rows. Original45mean scores and both-order logits must replay within1e-4, or stop interpretation and preserve a failure marker. Batch padding can differ from the parent's scoring batches; the tolerance is fixed before new forward passes.

## Planned readout, without selecting a fix

For every query, including all eleven previously accepted controls, report same-root accepted count out of18, other-root accepted count out of187, minimum/median/maximum, and counts/distributions separately by reference root. Root bank sizes differ, so maxima/top1 depend on bank composition. Preserve the original hashed positive and its percentile among eighteen same-root scores: `(number lower + .5*number equal)/18`. No alternative percentile convention.

Predeclared descriptive distinctions:

- Row-wide same-root failure: zero of eighteen music references accepted at the unchanged cutoff.
- Reference-sensitive query: at least one accepted and one rejected music reference.
- Gold-assisted coverage: at least one music reference accepted for a formerly rejected query. Selecting this reference uses the query's true class and is **an oracle diagnostic, not deployable retrieval or a repaired gate**.
- Competing-root cost: accepted other-root reference counts, any accepted wrong-root reference, and which root wins top1 across the entire205bank. Top1 is a descriptive reference comparison on fifteen music queries, not full-task accuracy or qualification.
- Direction dependence: absolute order-score gaps and directional cutoff disagreements across the grid. Keep the mean score; do not select the better orientation.

Mechanistic expectation to test: at least some selected-pair failures may have accepted alternatives, but this may coexist with large competing-root acceptance. A result diagnoses dependence on reference choice within this fixed bank; it does not isolate semantic facets, lexical overlap, weight learning or omitted context. No facet bins, manually chosen replacement examples, threshold sweep, resampling-based population claim or extra experiments follow.

## Boundaries and budget

All rows remain within the existing1,539fitting partition. The fifteen queries and parent outcomes are already inspected. Three thousand seventy-five correlated pairs do not create3,075independent examples; the query cohort remains15and reference bank fixed. No source labels or the fourteen provisional semantic flags are changed. Operational/distillation endorsement stays blocked and parent qualification stays failed regardless of grid outcome.

Freeze code/brief/source/plan and source-bound regenerated two-order tokens in git before scoring. One evaluation only. Forward active wall budget120seconds, enforced per batch, excluding loading/tokenization/audit/reporting. No retry, paid service, external machine, training or protected-final access. Independently replay the grid, original-cell tolerance and all summaries. Report cost as diagnostic batched forward time, not serving latency.
