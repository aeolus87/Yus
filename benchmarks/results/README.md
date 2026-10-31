# First local results — 31 October 2026

Four exploratory pretrained-baseline runs on the same 200 BANKING77 test requests, all 77 options, seed 87. Apple M4, 16 GB unified memory, macOS 26.6.2, MPS, float32. No model training occurred in these four runs.

- Embedding baseline, native query: **97/200 (48.5%)**, warmed median **4.88 ms**, p95 **7.60 ms**.
- Embedding baseline, repeated query: **113/200 (56.5%)**, median **5.31 ms**, p95 **6.82 ms**. Repetition fixed 20 errors and broke 4 formerly correct answers.
- Retrieval reranker, native query: **94/200 (47.0%)**, median **56.06 ms**, p95 **79.04 ms**.
- Retrieval reranker, repeated query: **71/200 (35.5%)**, median **74.72 ms**, p95 **100.81 ms**. Repetition fixed 4 errors and broke 27 formerly correct answers.

Both models have about 22.7M parameters, approximately 90.9 MB of float32 parameter tensors. That is not peak process or GPU memory. All four runs had zero request failures and zero observed truncation. Single-run timings are descriptive; the lower repeat-query p95 for the embedding baseline is not evidence that repetition is faster.

The result is a model-dependent prompt effect: repetition helped the embedding baseline and harmed the retrieval reranker. This does not establish superiority over Jev, Laya or any broad decision model. The retrieval model was pretrained for search relevance, not this intent-classification task. None of the softmax distributions are validated confidence estimates.

The two-local-shard run reproduced every one of the full embedding run's 200 choices and all aggregate metrics. Shard 0 contained 92 cases and shard 1 contained 108. Both ran on this same physical Mac; no second physical machine was connected. Per-worker latencies remain separate.

Dataset identity: `aa8e23e799835273970de34531ac91622f2b0af68b43d5549be162b72750c156`. The exact pinned source, sampling and models are documented in [the protocol](../README.md). Each result includes implementation identity, package builds, model revision, input-budget inspection and all per-case predictions.

This sample has now been inspected. Future model/prompt selection should use a separate development split and reserve a fresh final evaluation.

Files: [summary](summary.json), [embedding native](v1-cosine-native.json), [embedding repeat](v1-cosine-repeat.json), [reranker native](v1-cross-native.json), [reranker repeat](v1-cross-repeat.json), [two local shards](v1-cosine-two-local-shards.json).
