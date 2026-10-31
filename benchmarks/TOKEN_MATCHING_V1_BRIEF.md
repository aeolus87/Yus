# Frozen experiment brief: token evidence

## Problem

Our strongest tested reader is the six-layer, 22.74M-parameter contrastive banking specialist. It still misclassifies some close distinctions and typo requests. Compression pilots got faster but lost accuracy and rejection quality. The mechanism we now test is whether a single pooled meaning vector loses information that token-level matching can preserve. That explanation is a hypothesis, not an established diagnosis.

## Implementation instruction

Build one controlled comparison on the existing pinned MiniLM reader. Start both training arms from the same pretrained checkpoint, retain all six layers and the original instruction, use identical fitting/development groups and sampled messages within each seed, and change only the contrastive similarity function. Control: cosine between mean-pooled content vectors. Candidate: mean over content tokens of their maximum cosine match in the other message. Use contextual token vectors, mask padding and special tokens, exclude the shared instruction from scoring, and cap scoring at 64 content tokens in both arms. The encoder still has its original 256-token input budget. Record the scoring cap and any truncation; do not imply that long inputs are solved.

Use seeds 87, 137 and 2026, 400 fixed optimization steps, batches of 16 intents with two fitting messages each, AdamW learning rate 2e-5, weight decay 0.01, gradient clipping at 1 and contrastive temperature 0.1. Do not pick a training checkpoint using challenge or official-test results. Counterbalance arm order across seeds. Fixed steps match message exposure, not compute or training wall time. The earlier pilot used 200 steps and a slightly different pooling mask, so compare against the newly trained control, not just its historical score.

Fit the same deployment-head C grid on fitting messages, selecting C on development accuracy only. Evaluate both learned readers through (a) the same small pooled-vector classifier and (b) actual token matching to one cached fitting-example medoid per intent. Select medoids using fitting labels and vectors only. This is a 2-by-2 training/scoring ablation. The second scorer has extra reference storage and work; neither its vectors nor its cost disappear because neural parameter count is unchanged.

For rejection, apply the same pooled-vector nearest-fitting-example check to both scorers, using the original development-only 1% and 5% lower-quantile rules. This isolates classification scoring while preserving a common detector. There is no validated deployment threshold or conformal guarantee. Save both raw labels and gated decisions.

## Targets declared before training

Primary comparison: token-trained reader with pooled-head deployment versus pooled-trained reader with pooled-head deployment.

- Mean development accuracy gain across three seeds at least 0.005 absolute (0.5 percentage points).
- No seed's development accuracy regresses by more than 0.005 absolute.
- Mean repeated-official-cohort accuracy does not regress.
- Mean correct-and-accepted supported-short challenge count does not decrease, and mean unsupported accepted count does not increase, at the predeclared 1% development gate.
- Matched warmed full-handler median latency increases by at most 10%, with unchanged deployed neural architecture and reference-bank definition.

These gates determine whether the experiment earns further validation, not whether a release is proven safe. The existing official cohort and AI-authored challenge are inspected diagnostics, and challenge labels still need independent human review. Passing does not establish a reliable general decision engine. No best-seed substitution, test-based threshold tuning or retrospective target change.

Secondary exploration: report actual token-serving accuracy, rejection, p50/p95, reference bytes and neural parameter count for both training arms. Do not claim an accuracy gain as an overall upgrade if it comes with an unreported serving cost.

## Required proof

Tests must check exact MaxSim behavior with negative similarities and masked padding, correct query averaging, finite gradients and equivalence of the pooled-score loss to our current contrastive loss. Save model/head/prototype hashes, all per-case decisions, source/split digests, software versions, training losses and development trials. Reconstruct every saved checkpoint and replay challenge decisions. Audit case coverage, correctness and gates from raw outputs. Measure the two serving scorers sequentially on the same 77 clean requests for three repeats; disclose run order and runtime-memory limits.

## Scope

This is a FastFit-inspired similarity ablation, not a reproduction of its complete package or paper. It uses mean rather than summed query-token matches, fixed task-specific examples rather than class-name augmentation, no repeated dropout views, a different backbone/budget, and fitting-example medoids at serving. The primary source is [FastFit section 3](https://arxiv.org/html/2404.12365v1). No shrinking, token-aware teacher distillation, external API, paid training or default-CLI change is part of this experiment.
