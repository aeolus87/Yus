# First trained compact baseline

On 31 October 2026, a frozen `sentence-transformers/all-MiniLM-L6-v2` encoder plus a learned linear classifier achieved **2,641/2,880 correct (91.70%)** on a held-out BANKING77 test cohort. The matched untrained cosine baseline scored **1,411/2,880 (48.99%)** on these same requests. This is standard supervised intent classification, not a new architecture or a demonstrated general-purpose decision model.

## What was trained

The 22,713,216 encoder parameters stayed frozen. A 77-class logistic-regression head learned 29,645 coefficients and biases, for **22,742,861 total parameters**. The head is saved as safe JSON arrays and requires the pinned encoder from Hugging Face; it is not a self-contained full-model weight export. The encoder's float32 parameter tensors occupy approximately 90.85 MB. Peak runtime memory is not measured.

The head's regularization parameter was selected from `[0.1, 1, 10, 100]` by development accuracy, with smaller values winning ties. C=100 won. A positive scalar temperature was fitted by development NLL within `[0.5, 5]`; it was 0.97279 and cannot change the winning class. All four development results are retained in the report. No final-test result chose a setting.

## Data separation

- Source is the pinned upstream BANKING77 release documented in [the benchmark protocol](README.md), under CC BY 4.0.
- Seven official training rows exactly matching canonicalized text in the official test set were removed before fitting. Canonicalization collapses whitespace and ignores case; it does not detect paraphrase contamination or pretrained-model exposure.
- The remaining 9,996 training-source rows were group-split by canonicalized text: 8,995 fit rows and 1,001 development rows. Duplicate text groups cannot cross fit/development.
- The 200 test requests used in the initial prompt experiments were excluded from the new final cohort.
- The resulting **2,880 test requests** were evaluated after the model and all selected settings were written to disk. No test labels enter fitting, development selection or temperature fitting. Exact-text decontamination does inspect official test text, not its labels.

The development split serves both regularization selection and temperature fitting. The final cohort has now been inspected and should not become a repeatedly tuned leaderboard. Another task or fresh final evaluation is required for subsequent model-development claims.

## Speed

Apple M4, 16 GB unified memory, macOS 26.6.2, Apple MPS. Accuracy uses batched encoding; a separate **batch-one warmed timing sample of 200 requests** includes instruction/state tokenization, encoder execution and learned-head scoring. Median **4.58 ms**, p95 **6.80 ms**. Model loading is excluded. These are single-run local measurements, not production latency guarantees or a comparison with a remote API.

Encoding training-source rows plus fitting the head grid and temperature took **6.71 seconds**, excluding model loading/download and final-test evaluation. The encoder was not fine-tuned; this is not evidence that a whole model can be trained from scratch in that time.

## Reproduce

```sh
uv sync --extra models
uv run yus prepare-banking77 --limit 200 --seed 87 --output benchmarks/data/banking77-200.json
uv run python -m yus.train_linear --exploratory-dataset benchmarks/data/banking77-200.json --device mps --output benchmarks/models/banking77-linear-v1.json --report benchmarks/results/banking77-linear-v1.json
```

Use new output filenames if artifacts already exist. Use `cpu` or `cuda` as appropriate; different hardware and package builds can change timings and floating-point behavior. The routine preserves all setting trials, source hashes, split indices and final predictions. The benchmark runner's separate shard/merge support is tested locally; no second physical machine was connected for these measurements.

Artifacts: [learned head](models/banking77-linear-v1.json), [training and evaluation report](results/banking77-linear-v1.json), [implementation](../src/yus/train_linear.py).

The training measurement corresponds to code commit `e75c01a`. A later CLI command loads the frozen learned head for individual requests:

```sh
uv run yus classify --model benchmarks/models/banking77-linear-v1.json --device mps --text "My new card still has not arrived"
```

It returns an intent and five leading class probabilities. Out-of-domain requests still receive a banking label, so the command must not be used as a general decision engine.

## Limits

The learned label set is fixed to 77 banking intents. The model has no validated unknown-intent rejection, arbitrary candidate descriptions, ordinal scoring, arithmetic, multilingual support, or robustness guarantee. A 91.70% in-domain result does not establish 91.70% accuracy on another workflow. No matching Jev or Laya run was performed. The head probabilities are normalized classifier probabilities with a development-fitted temperature, not a guaranteed reliability score.
