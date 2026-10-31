# Contrastive reader pilot

One fixed supervised-contrastive training run improved several diagnostic slices without increasing the neural architecture's size. It is a promising experimental checkpoint, not a replacement for the default classifier or evidence of general superiority.

## What changed

The pretrained MiniLM reader was fine-tuned, rather than kept frozen. Each batch contained 16 randomly selected banking intents and two fitting examples per intent. A supervised contrastive loss pulls same-intent representations together and pushes different intents apart. These are random label-balanced batches, not explicitly mined hard negatives. The original query instruction, normalized 384-dimensional embeddings, 256-token limit and 77-label task remain.

The protocol was committed as `b570385` before training results. The first launch stopped before any optimization because the tokenizer returned non-tensor metadata; the restart preserves that metadata when moving tensors to MPS. There was one completed training run: seed 87, 200 steps, batch size 32, AdamW learning rate 2e-5, weight decay 0.01, contrastive temperature 0.1 and gradient norm clipping at 1. The 6,400 sampled input slots are drawn with replacement across steps, not a complete epoch over the 8,995 fitting rows. All encoder parameters are eligible for training. Seeded MPS execution is not a promise of bitwise reproducibility.

Reader training took 23.26 seconds, excluding download/load, feature extraction, classifier fitting and evaluation. A new logistic-regression head was fitted on the same fitting split, with C selected from the original grid by development accuracy. C=10 won with 931/1,001 development accuracy. No probability-temperature calibration was performed for this new head; its probabilities must not be compared as calibrated confidence. The classifier and thresholds were saved before challenge labels were loaded.

The 1% and 5% familiarity thresholds use only the original development embeddings. The development set was already used for head selection. There is no conformal guarantee. No challenge result chose the learning rate, step count, checkpoint or threshold.

## Ungated results

On the existing AI-authored challenge, pending independent human label review:

- Clean: original 69/77; trained reader 68/77 (88.31%).
- Typos: original 63/77; trained reader 68/77 (88.31%).
- Contrastive distinctions: original 18/24; trained reader 22/24 (91.67%).
- Long probes: original 0/9; trained reader 1/9. Long-input support remains inadequate.
- Unsupported inputs still receive a bank label without the optional gate.

The repeated 2,880-example official cohort improved from 2,641 to 2,661 correct, or 91.70% to 92.40%. That cohort was already inspected in earlier work: this is regression evidence, not a new untouched final test. Per-case replay decisions are saved separately.

## Rejection tradeoff

At the predeclared lower-1%-development-quantile operating point, the similarity threshold is 0.654390. Threshold numbers are not directly comparable across differently trained embedding spaces.

- Unsupported inputs: 39/40 rejected, compared with 38/40 for the frozen-reader gate. The remaining accepted outsider is a video-game password-reset request classified as `passcode_forgotten`.
- Clean inputs: four rejected, compared with 14 before. The new gate accepts 73, of which 65 are correct and eight wrong. It loses three correct ungated answers and rejects one wrong answer.
- Typo inputs: 13 rejected, compared with 25 before. The new gate accepts 64, of which 57 are correct and seven wrong. It loses 11 correct ungated answers and rejects two wrong answers.
- Contrastive inputs: all 24 accepted; 22 correct.
- Long inputs: all nine rejected, including the one newly correct answer.

The stricter 5% threshold still rejects 39/40 outsiders but rejects 25 clean and 34 typo inputs. Both operating points are preserved; neither is enabled in the default CLI. Reporting accepted accuracy alone would hide lost useful answers.

## Speed, saved checkpoint and limits

Warm batch-one reader + classifier + familiarity search median was 5.71 ms, p95 9.77 ms over all 227 challenge cases, M4/MPS. The frozen-reader gate's separate-run median was 5.56 ms. These runs are not a paired overhead measurement. The architecture remains MiniLM plus a 77-class head. The 13.8 MB reference matrix is additional to model/runtime memory; no new peak-memory benchmark was performed.

The full trained encoder is saved locally at `benchmarks/runs/contrastive-v1b/encoder/`. That directory is gitignored; trained weights are **not uploaded** to GitHub. The committed head and gate JSON files require that trained encoder, not the original Hugging Face checkpoint. Encoder file hashes are committed in the head/report. Reloading the saved encoder from disk reproduced all 227 diagnostic decisions; software versions and verification are recorded in `results/contrastive-v1-reload.json`. The existing `yus classify` command intentionally continues to load the original baseline.

This is one seed, one fixed budget and one task. The old challenge and official cohort are inspected development evidence. Gains need independent labels, fresh data and further seeds before a reliability claim. No Jev comparison, quantization result, general arbitrary-choice capability or new algorithm is claimed.

## Reproduction

From the repository root, choose a new directory; existing directories are refused:

```sh
uv sync --extra models
uv run pytest -q
uv run python -m yus.contrastive --device mps --output-dir benchmarks/runs/contrastive-repeat
```

The output directory holds protocol, saved encoder, head, thresholds and result. Check [the full result](results/contrastive-v1.json), [reloaded official-cohort predictions](results/contrastive-v1-official-replay.json), [checkpoint verification](results/contrastive-v1-reload.json) and [implementation](../src/yus/contrastive.py).

The contrastive objective follows the established idea of pulling same-label examples together and separating different labels; see [Sentence Transformers loss documentation](https://www.sbert.net/docs/package_reference/sentence_transformer/losses.html). This is a small custom supervised-contrastive pilot, not a full SetFit reproduction.
