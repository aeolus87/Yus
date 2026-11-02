# One satisfaction fine-tune: rejected

One independently cleared experiment on 3 November 2026: stock MiniLM initialization, 22,713,216 eligible encoder parameters, 128 fixed steps, balanced positive/negative cosine hinge loss, raw complete text, no additional head. Only the 64 qualified fitting requests supplied gradients. The 16 calibration and 16 development requests were separate. No uncertainty probes, original protected requests, training extension, sweep or cutoff rescue.

## Result

On fitting requests, correct accepted supported answers rose from 11/32 to 31/32; the trained model accepted one wrong supported answer. Forced choices rose 27/32 to 31/32. Deterministic whole-fit pair loss fell from 0.336199 to 0.069753. These are fitting diagnostics, not validation.

On new development operations, forced-correct choices fell from 7/8 to 6/8 and useful correct acceptance fell from 4/8 to 3/8. Supported refusals rose from 4/8 to 5/8. Unsupported acceptance fell from 2/8 to 0/8. Neither arm accepted a wrong supported development answer. The overall action-or-refusal count rose 10/16 to 11/16 because more unsupported cases were refused; it must not hide the useful-answer and ranking regressions. The candidate fails the frozen absolute and strict-useful-gain targets.

Calibration forced ranking is 4/8 for both models. Each accepts two wrong supported calibration answers despite excluding all designated calibration none cases. Setting a refusal cutoff is not proof of correct routing or population calibration.

The saved traces show a concrete regression: the candidate refuses a valid UTF-8 byte-count request previously accepted, while correctly refusing two old false acceptances involving character-array versus byte-array output and text versus integer byte counts. It also loses the first-split-pair ranking. A fitting keys-versus-values error remains even with both scores around 0.98, illustrating why a low mean loss does not establish correct tail decisions. These observations constrain this recipe and tiny dataset; they do not identify a unique neural cause or prove all independent encoders incapable.

## Training and cost

All 128 optimizer steps completed in 17.097 seconds. Tensor fingerprints changed and a sampled parameter changed by up to 0.00165454. Fresh saved-model reload reproduced the fixed fitting-only probe exactly. Training/reload peak process RSS was 842.023 MB, below the separate 4 GB training budget.

Candidate warm repeated whole-handler p95 at 2/4/8 tools: 16.209 / 12.120 / 10.376 ms. Fresh model-ready first-use p95 (maximum of three trials): 200.843 / 191.006 / 176.119 ms, failing 100 ms. Launch-to-first p95: 3.291 / 3.278 / 3.129 seconds, including research guards and imports. Candidate peak serving process RSS: 710.263 MB; checkpoint: 90.864 MB. Both arms meet weights, RSS and warmed-cost gates, but miss first use. Sequential measurements are descriptive, not proof of a speed effect from changed weights. No HTTP latency claim.

## Artifacts and limits

`summary.json` records the matched counts and costs. `execution/` preserves all 31 worker outputs, profiles, logs, training evidence and final report. `execution-verification.json` independently replays the saved scores, cutoffs, gradients/exposures, tensor-change evidence and timings without a model rerun.

The learned checkpoint stays locally at `benchmarks/runs/satisfaction-training-v1/train-01/encoder/`; hashes and sizes are committed in `encoder-manifest.json`. Weights are gitignored and not uploaded to GitHub. The prior default router and all older checkpoints remain unchanged.

This is a small controlled, provisionally AI-reviewed source-contract pilot: eight supported development requests across two Rust source menus, with related semantic patterns across ecosystems. It is not human-gold, a natural-user benchmark or a population reliability estimate. Resource menus with eight tools measure cost, not eight-tool semantic accuracy. Research vector cache capacity is eight, not production 256. MPS seeds do not promise bitwise repeatability.

Next work is to inspect the saved transfer failures and supervision coverage before another separately frozen study. Do not advance this model or distill its outputs into labels. No further optimizer step, threshold search or protected evaluation is justified by this result.
