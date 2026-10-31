# First implementation and benchmark protocol

Yus currently provides a reproducible evaluation runner around existing pretrained models. It does not contain a newly trained decision model, distributed training, or a claim to outperform Laya or Jev.

## Install

```sh
uv sync --extra models
uv run pytest -q
uv run yus --help
```

Python 3.12 or newer is required. `uv.lock` fixes package resolution. Workers must use compatible package versions; full runtime builds, Python, device and OS are recorded in each result. The optional `models` extra downloads dependencies. The first model run downloads its pinned public checkpoint through Hugging Face. No remote model code is trusted.

## Dataset and attribution

The initial benchmark is a deterministic sample of 200 BANKING77 test requests (seed 87), with all 77 candidate intents retained. Labels replace underscores with spaces; no human-written descriptions, retrieved shortlists, training examples or calibration fitting are added. This is a narrow intent-classification experiment, not a broad decision-model leaderboard.

Source: [PolyAI task-specific datasets](https://github.com/PolyAI-LDN/task-specific-datasets/tree/57ec275d8078af65b7731c2a98be812d844a6d6b/banking_data), pinned revision `57ec275d8078af65b7731c2a98be812d844a6d6b`. BANKING77 is by Iñigo Casanueva, Tadas Temčinas, Daniela Gerz, Matthew Henderson and Ivan Vulić, [Efficient Intent Detection with Dual Sentence Encoders](https://arxiv.org/abs/2003.04807), 2020. The upstream dataset is [CC BY 4.0](https://github.com/PolyAI-LDN/task-specific-datasets/blob/57ec275d8078af65b7731c2a98be812d844a6d6b/LICENSE). Data transformations here: seeded sampling, stable case IDs, supplied option labels, and a fixed instruction. Original case contents are downloaded by the prepare command rather than committed.

```sh
uv run yus prepare-banking77 --limit 200 --seed 87 --output benchmarks/data/banking77-200.json
```

Dataset identity includes content, candidates, order, provenance and sample selection. Preparation refuses to overwrite a file.

## Two small baselines

- `cosine`: `sentence-transformers/all-MiniLM-L6-v2`, revision `1110a243fdf4706b3f48f1d95db1a4f5529b4d41`. Encodes the instruction and state, caches all candidate-label vectors, and scores cosine similarity. Existing general embeddings, not a trained typed-decision head.
- `cross`: `cross-encoder/ms-marco-MiniLM-L6-v2`, revision `233902d25c440f23af6f7d6e94d2946bac0bee0a`. Scores the instruction/state against each candidate label. This is a retrieval reranker, not a model specifically trained for banking-intent classification. Its results should not be generalized to every cross-encoder architecture.

Both cards declare Apache-2.0. Both run in float32. Their scores are normalized with softmax to provide a consistent output schema, but those distributions are **uncalibrated preferences**, not validated confidence. The default scale of cosine and reranker scores differs; their calibration metrics must not be interpreted as a controlled comparison of architecture quality.

`--variant repeat` repeats the instruction and state inside the query. This is a small-model ablation, not an exact reproduction of KnowLine's chat-template rereading. Its value must be measured rather than assumed.

```sh
uv run yus run --dataset benchmarks/data/banking77-200.json --backend cosine --device mps --worker mac-a --output benchmarks/runs/cosine.json
uv run yus merge --dataset benchmarks/data/banking77-200.json --runs benchmarks/runs/cosine.json --output benchmarks/results/cosine.json
```

Use `cpu` or `cuda` on workers without Apple MPS. Outputs refuse overwriting. The current runner writes each shard at completion; interrupted shards must be rerun. Model-load failure aborts the command. Per-request exceptions are retained and counted as wrong.

## Multiple machines

This distributes **benchmark cases**, not a single model's weights or gradient training. Each worker needs its own model copy. No cross-machine service, shared credentials or exposed port is required. Machines can run offline after dependencies, checkpoint and dataset are cached.

1. Use the same Yus code revision and lockfile on every worker.
2. Prepare the dataset once and copy the identical JSON to every worker. Verify the dataset hash in run artifacts.
3. On machine A, run shard 0; on machine B, run shard 1. Replace `mps`/`cuda` to match the actual device.

```sh
# Machine A
uv run yus run --dataset benchmarks/data/banking77-200.json --backend cosine --device mps --worker machine-a --shard-index 0 --shard-count 2 --output benchmarks/runs/a.json

# Machine B
uv run yus run --dataset benchmarks/data/banking77-200.json --backend cosine --device cuda --worker machine-b --shard-index 1 --shard-count 2 --output benchmarks/runs/b.json
```

Copy both outputs to one machine, then merge:

```sh
uv run yus merge --dataset benchmarks/data/banking77-200.json --runs benchmarks/runs/a.json benchmarks/runs/b.json --output benchmarks/results/two-workers.json
```

The merger rejects missing, duplicate, foreign or incomplete shard outputs and incompatible data/configuration/implementation identities. Package build suffixes are recorded per worker, while base versions must match. Identical float32 declarations on different hardware do not guarantee identical floating-point outputs; hardware remains visible in the report. Latencies stay per worker and are never pooled into a misleading single speed number.

## Measurements and limits

The runner records warmed per-request wall time with GPU synchronization. It includes query tokenization, encoding, scoring and output construction. Candidate-vector preparation and one warmup request are excluded from request timings and included in setup time, which also includes model loading or download. Token-budget inspection runs outside request timing. Network download time makes first-load setup incomparable with a warm checkpoint cache.

Model parameter count, parameter bytes, maximum input tokens and requests exceeding the sequence limit are recorded. Parameter bytes are not peak RAM or GPU memory; peak memory is not measured yet. Timing varies with other applications, power state and host load. Single-run p50/p95 results are descriptive, not stable hardware performance guarantees.

Accuracy includes every expected case, with failures/missing answers explicitly wrong. NLL and Brier use a uniform-distribution penalty for failures; ECE is explicitly successful-outputs-only and reports its denominator. Invalid probability payloads are rejected. The CLI merger requires complete shard accounting even though the lower-level scorer can diagnose missing outputs.

Do not tune on this test sample and continue calling it an untouched final test. Subsequent prompt/model selection needs a separate development split and a larger held-out final evaluation. Pretrained-model exposure to public benchmarks is unknown. No Jev API or Laya evaluation is implemented in this first version.
