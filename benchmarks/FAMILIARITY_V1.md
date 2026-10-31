# Nearest-example rejection experiment

The unchanged banking classifier now has a reproducible experimental familiarity gate in `src/yus/familiarity.py`. It compares each normalized request embedding with 8,995 fitting examples and rejects requests whose maximum cosine similarity is below a threshold. No second neural reader is used. This is an experiment runner, not an enabled policy in `yus classify`.

Thresholds were computed exclusively from 1,001 original development inputs, at predeclared lower 1% and 5% quantiles, before challenge inference. The original classifier already used these development rows for model selection and temperature calibration. No conformal or population error guarantee is claimed. Challenge cases were previously inspected and are AI-authored diagnostic labels pending independent human review.

At the less restrictive threshold, 0.839619:

- Unsupported requests: 38/40 rejected; two still accepted.
- Clean banking requests: 14/77 rejected, including 14 previously correct answers. Of the 63 accepted, 55 were correct and eight wrong.
- Typo banking requests: 25/77 rejected, including 20 previously correct answers. Of the 52 accepted, 43 were correct and nine wrong.
- Contrastive requests: all 24 accepted, with the same six errors as before.
- Long inputs: all nine rejected. This does not recover their intended labels or solve long-input handling.

At the stricter threshold, 0.883610, 39/40 unsupported requests were rejected, but so were 35/77 clean requests and 44/77 typo requests. This operating point is also unsuitable as a default.

The development rejection fraction does not transfer to this challenge: about 1% on development becomes 18.2% on clean authored inputs and 32.5% on typo inputs at the first threshold. Familiarity and correctness are different: all clean errors still passed that threshold. A reduction in unsupported answers must be reported alongside lost correct answers.

Warm batch-one median was 5.56 ms and p95 7.87 ms over 227 cases on Apple M4/MPS. Search used one BLAS thread. Earlier ungated median was 4.16 ms in a separate run; this is not a paired latency-overhead measurement. Reference vectors occupy 13,816,320 bytes (about 13.8 MB), excluding labels, text, model, runtime and other memory. Vectors are rebuilt from pinned upstream data by the runner rather than saved as an additional deployment artifact.

The saved model and challenge digests match the previous reliability evaluation. This experiment does not retrain the encoder/head, alter the existing classify command, or select a production threshold. The next useful comparison is task-aware contrastive encoder training with both near-domain rejection and retained correct answers measured on separate data. A useful additional ablation would compare embeddings with and without the shared banking instruction; no result for that ablation is claimed here.

Reproduce from the repository root with a new output path:

```sh
uv sync --extra models
uv run python -m yus.familiarity --device mps --output benchmarks/results/familiarity-repeat.json
uv run pytest -q
```

Full scores, decisions, thresholds and per-slice counts are in [the result](results/familiarity-v1.json). Existing output files are never overwritten.

Research basis: [intent-specific KNN contrastive learning](https://aclanthology.org/2022.acl-long.352/) and [deep nearest-neighbor OOD detection](https://arxiv.org/abs/2204.06507). This runner implements a simple frozen-embedding maximum-similarity baseline, not a reproduction of either full paper.
