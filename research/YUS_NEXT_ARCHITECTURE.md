# Next architecture research, 31 October 2026

The current result does not establish a strong general decision engine. It is one task-specific contrastive MiniLM pilot, one seed, with inspected diagnostic data. The next research question is whether better training can support a materially shallower deployed reader, while separately removing the embedding table's storage bottleneck.

The ten-method evidence ledger, primary links, limitations and proposed tests are in [yus-next-architecture.json](yus-next-architecture.json). Priority order is engineering judgment about Yus, not a benchmark ranking. Paper claims are external evidence, not methods reproduced here. This review inspected primary paper pages, selected full-text method/ablation sections and official package documentation; it is not an exhaustive systematic literature review. Code/checkpoint licensing must be checked before importing any new implementation.

## Local weight audit

Reading tensor shapes from the saved contrastive checkpoint gives 11,720,448 word-embedding parameters, 10,646,784 transformer-layer parameters and 345,984 others. Total encoder: 22,713,216. Word embeddings account for 51.60%. The classifier adds 29,645.

Removing half the equal-sized processing layers leaves an estimated 17,389,824-parameter encoder. It does not halve total size. Replacing the 30,522-by-384 word table with 30,522-by-64 codes and a shared 64-by-384 projection would use 1,977,984 parameters for that portion. Combining that hypothetical table with three original-width layers and the head gives 7,677,005 parameters, around 30.7 MB in float32. This assumes the other tensors remain unchanged and excludes extra biases or training-only modules. It is arithmetic, not a checkpoint, accuracy result, latency prediction or application-memory measurement.

## Recommended path

First establish a three-layer student trained on gold labels, then compare ordinary teacher-probability distillation at the same size. Only after that add token-level teacher evidence and attention-relation supervision as separate ablations. A teacher can consume more training compute while deployment still uses one small reader. The teacher should be development-selected, and gold labels must remain authoritative when teacher predictions are wrong. A student copying a weak teacher cannot be assumed to beat it.

Factorized embeddings are a separate size experiment. Initialize from a low-rank approximation of the existing table, then recover through training. Rank 64 and 128 are trial settings, not validated choices. Measure rare tokens and typos as well as average accuracy. An added projection can hurt latency even while saving bytes.

Token matching should initially live in the teacher. Deploying full token-by-token matching would add computation and reference storage. Distilling its benefits into a pooled student is our proposed combination, not something the cited FastFit results prove. Whether that transfer preserves distinctions is the central uncertainty.

Weight averaging is a lower-risk later ablation for compatible readers from the same initialization. Refit the classifier after mixing encoders instead of assuming independently fitted heads remain aligned. Select mixtures with development data only. This may improve accuracy without extra serving models, but does not itself reduce latency.

## Routes with important catches

Static embeddings are worth a speed baseline, but order-insensitive pooling is an unsuitable sole reader for general decisions involving swapped roles or negation. A cascade must report the fallback rate, full combined footprint and p95, rather than presenting only the fast first stage.

Early exit can reduce average processing while retaining the full model on disk. Agreeing early classifiers may still be wrong, and tiny MPS workloads can be dominated by dispatch overhead. Fixed-depth students are a simpler control. Matryoshka output-dimension truncation saves reference storage/search work, but does not by itself skip the transformer that produced the vector.

Character-fragment lookup is an interesting higher-risk redesign. Replacing MiniLM's input representation is not a tokenizer swap that preserves pretrained behavior. Keep it behind the simpler factorization experiment. Smaller token tables and fewer layers solve different costs.

No candidate was established to be rare by adoption measurements. These components have substantial prior art. The opportunity is a carefully validated combination and useful implementation; no novelty or undiscovered-method claim is justified by this search.

## Experimental standard

Use three fixed seeds, one frozen selection policy, and distinct fitting, model-selection, rejection-calibration and final-evaluation groups. The current official cohort and authored challenge remain inspected diagnostics. Add CLINC150 with its unknown-intent cases and a second task before claims about broad decisions. Public evaluation data cannot prove no pretrained exposure. Fresh independently reviewed cases are still needed.

Compare gold-only, ordinary distillation, token-aware distillation, relation distillation and factorization independently before combining them. Include lexical/static baselines. Report correct accepted answers, unsupported acceptance and supported rejection together at matched operating points. Rejection is not an accuracy improvement when it merely throws away useful answers.

Measure warm median/p95, startup, weight bytes, observed runtime memory and burst throughput. CPU and MPS are separate results. Fewer mathematical operations are not a measured speedup. Do not add overlapping RSS/MPS memory views. Current timing is around 5.7 ms including nearest-example search; no speed target is an achieved result.

No model training, weight modification or new accuracy benchmark was performed during this research turn. Only the saved tensor inventory was audited locally.
