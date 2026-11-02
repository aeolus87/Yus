# Trained Yus reader versus MiniLM and TinyBERT

One independently approved14-worker extension on2November2026. The selected Yus checkpoint is `contrastive-v1b`, final200steps, seed87, selected by complete auditable provenance before any new score. All9trained-encoder assets match committed historical hashes. No training, checkpoint search, cutoff rescue, retry or held-out access.

This is explicitly a new **encoder-only transfer adapter**: raw request/tool prose, normalized cosine, capacity8cached tool vectors. The native banking instruction,77-class classifier and familiarity gate are excluded. It is not the original banking system's accuracy, nor evidence that this is our best trained checkpoint. Weights remain22,713,216encoder parameters. The first frozen-encoder banking head would reuse stock MiniLM embeddings and cannot directly select arbitrary supplied tool IDs.

All three arms use the same32calibration and32development requests with independently reviewed complete valid-option sets. Prior two-arm score and cost outputs are reused read-only; the trained arm ran later. These are already inspected exploratory examples, not fresh confirmation. Each model independently receives one cutoff from its16known-none calibration cases under the same fixed rule.

Supported development forced choices: stock MiniLM9/16(56.25%); trained Yus10/16(62.5%); TinyBERT11/16(68.75%). All three accept0/16correct supported answers, refuse16/16supported requests, and refuse16/16known-none requests. All three therefore make16/32(50%)correct action-or-refusal decisions. Do not confuse forced ranking with useful accepted answers.

Yus fixes one stock error (requesting the first matching index) and introduces none relative to stock, but its score still puts the unsupported hexadecimal-text-instead-of-bytes case highest among calibration negatives. Output compatibility remains unresolved. These one- and two-case ranking differences do not establish a general ranking winner.

Yus checkpoint90,864,192bytes; serialized nine-file bundle91,588,720bytes; peak processRSS562,331,648bytes. Warm repeated whole-handler p95 at2/4/8tools:9.945/10.529/12.713ms. Fresh model-ready first p95(maximum of three trials):127.307/130.800/138.191ms, all above100ms. Launch-to-first p95:2.753/2.932/2.879seconds including research guard hashing and imports. Timing runs are sequential observational measurements, not simultaneous paired hardware comparisons. No HTTP latency claim. Native cachepressure diagnostic uses8entries, not the production256entrycache.

See `summary.json`, `saved-quality-analysis.json`, `execution-verification.json` and the byte-identical `execution/`archive. Old fresh25624held-out requests remain unopened. Codec direction is calibration-only with both directions offered; inverse-only refusal is untested. Complete descriptions peak at120tokens, so this is not a full256token quality claim. No runtime promotion follows.
