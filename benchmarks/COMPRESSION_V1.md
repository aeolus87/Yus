# Shallow reader and lookup-table compression experiments

This experiment tests smaller deployed readers against the saved six-layer contrastive teacher. It does not replace the default classifier. All evaluation data here was previously inspected; the authored challenge still needs independent human label review.

## Observed outcome

All 18 runs completed. None met the accuracy of the existing teacher. On the repeated 2,880-example official cohort, that single teacher checkpoint scored 92.40%; three-seed student means were:

- Gold-label cross-entropy: **89.54%**, seed range 89.41–89.69%.
- Gold plus probability distillation: **89.27%**, range 89.17–89.48%.
- Rank-64 plus probability distillation: **86.86%**, range 86.67–87.22%.
- Supervised contrastive control: **89.57%**, range 89.41–89.72%.
- Contrastive plus teacher-vector matching: **89.49%**, range 89.31–89.58%.
- Rank-64 contrastive plus teacher-vector matching: **87.80%**, range 87.50–88.02%.

These are the means of three seeds on identical cases, not confidence intervals or fresh generalization estimates. The two uncompressed student objectives differ in a tiny fraction of cases; there is no evidence here of an important improvement from either distillation objective. Vector matching improves the compressed version relative to the first compressed family, but those families also differ in their gold training objective, so that comparison does not isolate vector matching alone. A factorized contrastive-only arm was not run.

All ordinary three-layer students have 17,419,469 parameters including their deployment head, approximately 69.7 MB of float32 parameter tensors. Both factorized variants have **7,677,005 parameters**, approximately **30.7 MB**. This is approximately 66% fewer parameters than the teacher, with a clear quality cost. Reference storage remains another 13.8 MB, outside those tensor totals.

The teacher's median-of-three-repeat handler medians were 6.21 ms and 6.66 ms in the two families. Student arm summaries were 4.37–4.52 ms. These observations support lower latency on this local workload, not a universal architecture speedup. Full definitions and raw repeat measurements follow below.

Rejection also regressed. At the predeclared 1%-development-quantile gate, the teacher rejects 39/40 unsupported authored requests and retains 144/178 correct supported-short answers. Student mean unsupported rejections range from **13.3/40** (factorized probability distillation) to **33.7/40** (contrastive control). Mean correctly answered and accepted supported-short cases range from **129.3/178** to **139.7/178**. None restores the teacher's combined useful-answer and rejection behavior on this diagnostic mix. All nine long probes fail ungated for every student.

No candidate is promoted as an upgrade. These outcomes reject the tested short-budget recipes for that purpose; the smaller checkpoints remain useful experimental artifacts.

## Protocol and controls

The first family was frozen in commits `0196ec4` and `d11fae6` before running. It compares a three-layer reader trained on gold labels, the same architecture trained on gold plus teacher-probability distillation, and a rank-64 factorized version trained with the same distillation objective. Each arm uses seeds 87, 137 and 2026, 200 optimization steps, 32 examples per step, the same label-balanced sampled requests within a seed and the same fitting/development split as prior work.

The three retained pretrained layers are zero-based indices 0, 2 and 4. The learning rate is 2e-5 for the reader and 1e-3 for the temporary linear training head, with AdamW weight decay 0.01 and gradient clipping at 1. Distillation adds KL(teacher || student) at temperature 2, multiplied by temperature squared, with weight 1 relative to gold cross-entropy. Embeddings are normalized before that training head. Teacher targets come only from fitting requests, but the teacher previously trained on those same rows; this is ordinary in-sample teacher distillation, not out-of-fold supervision.

The second family was frozen in `e95594a` after inspecting first-family failures. It compares three-layer supervised contrastive training, contrastive training plus teacher-vector matching, and the rank-64 version with both objectives. Vector matching minimizes mean one-minus-cosine similarity to the teacher's normalized meaning vectors, with weight 1. It is not attention-relation distillation or token-level FastFit training. The same three seeds, step count and encoder learning rate apply. This follow-up is explicitly adaptive development, not independent confirmation.

The word table is factorized with a CPU SVD of the original pinned reader's pretrained table: retain 64 singular components, then fine-tune both the code table and projection. It preserves the token vocabulary and 384-wide downstream representation. It is a low-rank initialization plus recovery pilot, not a new pretrained tokenizer.

Every model receives a new logistic-regression deployment head, fitted on fitting examples. C is selected from 0.1, 1, 10 and 100 using development accuracy only. The temporary training head is discarded. The new deployment heads are not probability-calibrated. Familiarity thresholds use development-only lower 1% and 5% quantiles, not unknown-input labels; no conformal or population guarantee follows.

The six-layer teacher is re-evaluated in each family using the same encoder, head, cases and handler. It is a previously selected single checkpoint, not a newly trained three-seed six-layer control. Thus teacher-versus-student comparisons also differ in training history and selection; only within-family student arms have the matched training setup described above.

## Results and saved evidence

The [audited summary](results/compression-v1-summary.json) contains mean and range of repeated official-cohort accuracy across three seeds, parameter counts, timing summaries, diagnostic slice counts and rejection tradeoffs. Individual outputs, all official and challenge decisions, head arrays and checkpoint hashes are archived in [the result directory](results/compression-v1/). No best-seed score is substituted for the mean.

The official cohort is the same 2,880 requests used previously, with original exploratory requests excluded. Repeated use makes it regression evidence rather than an untouched final test. Three seeds reuse the same requests; they do not triple the independent evaluation sample size. The 227-case authored challenge is also already inspected. All model results are retained, including regressions.

Timing includes tokenization, batch-one reader execution, deployment-head scoring and nearest-example familiarity search against 8,995 reference vectors. Each checkpoint has three repeats over the identical 77 clean inputs. Per-seed latency is the median of the three repeat medians; an arm's summary is the mean of its three seed values. It is not pooled request p50. Encoder-only times and each repeat's p95 remain in the raw reports. Models execute sequentially on M4/MPS; fixed run order, thermal state and caches limit causal speed comparisons. No startup, CPU serving, concurrent production load or peak-memory benchmark is claimed here.

Parameter tensor byte estimates assume float32 and include the 77-class deployment head. They exclude reference vectors, tokenizer, serialized metadata, Python/runtime memory and accelerator allocations. The factorized student retains the same 384-dimensional reference bank, approximately 13.8 MB.

Each checkpoint is reconstructed from the pinned original model, explicit layer selection and optional factor module, then loaded from safe tensors. All 227 challenge choices are replayed and checked before the runner records success. The archive audit additionally checks checkpoint/head hashes, unique complete case coverage, correctness counts and every rejection count against raw decisions.

Trained encoder weights remain local under `benchmarks/runs/compression-v1/` and `benchmarks/runs/compression-features-v1/`; they are gitignored. Committed head arrays are not standalone models and must be paired with their exact checkpoint hashes. Existing classification behavior and earlier model artifacts remain unchanged.

## Reproduce

From the repository root, with the prior contrastive teacher checkpoint available locally:

```sh
uv sync --extra models
uv run pytest -q
uv run python -m yus.compression --family logits --device mps --output-dir benchmarks/runs/compression-repeat
uv run python -m yus.compression --family features --device mps --output-dir benchmarks/runs/compression-features-repeat
```

Output directories must be new. A fresh checkout also needs the teacher produced by the documented [contrastive pilot](CONTRASTIVE_V1.md); these experiments verify its recorded file hashes and intentionally refuse a different teacher. Seeded MPS training is not guaranteed bitwise reproducible. The archiving/audit script uses the original run-directory names so its complete snapshot is preserved rather than silently overwritten.

These are fixed short-budget experiments, not training-to-convergence or exhaustive architecture searches. A failure here rejects the tested recipe as an upgrade; it does not prove that shallow readers, distillation or factorization cannot work. Token-aware teachers, attention-relation distillation, longer recovery budgets and other ranks have not been evaluated by these runs.

## Post-experiment structural audit

The trained teacher's word table was inspected with an exact CPU singular-value decomposition after all timing runs finished. The best rank-64 approximation retains approximately **45.15% of squared Frobenius norm**, with relative Frobenius reconstruction error approximately 0.741. Rank 128 retains 66.13%, rank 192 retains 79.33%, and rank 256 retains 89.10%. The [spectrum audit](results/compression-v1-spectrum.json) records the tensor and values.

This does not measure retained semantics or predict classification accuracy. It also audits the trained teacher, whereas student initialization factorizes the original pretrained table. It shows that rank 64 is not a near-lossless matrix approximation of this trained table; treating recovery training as a trivial step would be unjustified. A next controlled experiment should test a longer recovery budget and a higher rank independently, with matched controls, instead of assuming the compression itself is harmless.
