# Yus

Research toward smaller, efficient AI decision models.

Yus explores whether models that choose among supplied answers can use less storage and memory while retaining reliable decisions across unfamiliar tasks.

## Status

An **experimental runtime-choice API** now accepts 2–8 caller-supplied English action descriptions and returns an option ID or abstains, with actual local inference and no retraining when choices change. It uses the original compact MiniLM encoder. Its first scoped commerce acceptance check **failed quality/coverage targets**: 69/80 supported choices ranked correctly, but only 13/80 correctly accepted under the frozen refusal rule. It refused 20/20 unsupported examples. These are AI-authored provisional cases, not a general reliability claim. [Run the API/demo](docs/runtime-options.md) or read the [complete acceptance result](benchmarks/RUNTIME_OPTIONS_V1.md). The banking specialist below remains separately available.

Initial implementation: pretrained compact baselines, deterministic benchmark preparation, multi-machine evaluation shards and strict result merging. A first task-specific model trains a small BANKING77 classifier head over a frozen 22.7M-parameter encoder. It scored 2,641/2,880 (91.70%) on test requests excluded from the initial exploration, with a warmed median of 4.58 ms on an Apple M4. This is a fixed-label intent classifier, not a general typed-decision model. A local Laya English comparison is documented in the reliability report; Jev has not been run. Published competitor measurements in the research notes remain external results.

```sh
uv sync --extra models
uv run pytest -q
uv run yus --help
```

See the [benchmark protocol and multi-machine instructions](benchmarks/README.md) for installation, pinned models, attribution, reproducible commands and measurement limits. Workers run separate benchmark cases; distributed model training is not implemented.

See the [trained baseline report](benchmarks/TRAINED_BASELINE.md) for data separation, the learned head, exact results and limitations.

The [frozen reliability challenge](benchmarks/RELIABILITY_V1.md) exposes lower typo/contrast accuracy, no unsupported-input rejection and failures on overlength inputs. It includes an actual local Laya English comparison. Challenge labels are AI-authored and pending independent human review. The original 91.70% score must not be presented as general-purpose reliability.

The [nearest-example gate experiment](benchmarks/FAMILIARITY_V1.md) measures rejection alongside lost correct answers. A subsequent [contrastive reader pilot](benchmarks/CONTRASTIVE_V1.md) improves typo/contrast accuracy and that rejection tradeoff, with one fewer correct clean answer. These are inspected diagnostic results from one seed. Experimental checkpoints do not replace the default classifier.

The [compression experiments](benchmarks/COMPRESSION_V1.md) test six shallow-reader recipes across three seeds each. They reduce local latency and, with factorized embeddings, parameter count to 7.68M, but all lose accuracy versus the existing six-layer reader. No smaller checkpoint is promoted as an upgrade.

The [token-matching ablation](benchmarks/TOKEN_MATCHING_V1.md) freezes the issue and success targets before six matched training runs. Token-level training fails the targets: 91.61% mean repeated-official accuracy versus 92.37% for whole-message training, at essentially equal pooled-serving latency. It is a bounded FastFit-inspired experiment, not a full FastFit reproduction.

The [two-task training-adequacy panel](benchmarks/ADEQUACY_V1.md) uses new source-bound partitions, separate selection/calibration, 33,600 updates and independent research/verification roles. The preselected CE challenger fails its upgrade gates: BANKING improvement is inconclusive and CLINC unsupported acceptance worsens. A preregistered secondary hybrid recipe improves both task accuracies and rejection, but remains exploratory on those inspected accuracy cohorts. No default model is promoted.

The [new-task hybrid confirmation](benchmarks/HYBRID_CONFIRMATION_V1.md) improves HWU64 clean accuracy 90.49%→91.33%, but correctly accepted supported fraction falls 87.52%→87.27%, failing the complete upgrade rule. A separate 200-request CLINC rejection supplement improves false acceptance 7.83%→4.83%. Matched existing-checkpoint hybrid latency stays within 5% of SupCon on both tasks. These narrow findings do not establish broad reliability; compression and default promotion remain deferred.

## Current research

The [reusable experiment pipeline](docs/experiment-pipeline.md) now runs data checks, frozen-input smoke/training stages, independent calibration and gated evaluation. Real optimizer/save/reload and fresh-process scoring checks pass on artificial inputs; the current real corpus correctly remains blocked. [Pipeline verification](benchmarks/PIPELINE_V1.md).

The [action-applicability source qualification](benchmarks/APPLICABILITY_V1_FEASIBILITY.md) completed 40 public-source attempts with blind AI review. Exact native-label conversion agreement is 29/33 eligible cases (87.88%), below the proposed 90% screen. A corrected 33-case seed is saved, but larger-corpus qualification remains necessary; no training or promotion occurred.

The [post-failure reliability research decision](research/YUS_RELIABILITY_DECISION_2026_11.md) recommends qualifying action-applicability labels before one role-marked, task-trained shared-encoder experiment. It includes independent methods, architecture and skeptical reviews, prior art and negative results. This is a research proposal; no new model was trained or promoted.

The [tiny entailment qualification](benchmarks/TINY_NLI_V1_RESULTS.md) is closed at development: the 12.75M candidate ranked 11/20 supported actions correctly versus MiniLM’s 18/20, and accepted 19/20 unsupported requests under the matched new calibration rule. It was not promoted; fresh confirmation and old regression cohorts remain unscored in that experiment. The original runtime/profile is unchanged.

- Investigate multilingual embedding compression, a major share of Laya multilingual’s parameters.
- Evaluate quality across unseen workflows, languages, candidate counts, and abstention conditions.
- Separate model improvements from preprocessing, caching, and multi-pass system improvements.
- Keep supported findings separate from untested hypotheses.

## Evidence

- [Detailed research dossier](research/laya-research.html) — download and open in a browser.
- [Evidence ledger](research/laya-evidence-ledger.json) — 20 notes with primary sources, limitations, and revision pins.
- [Source manifests](research/laya-source-manifests.json) — source snapshot URLs and hashes.

## Competitor research

The expanded review covers 247 configurations in a pinned Decision Index 0.4.1 snapshot, with 63 primary-document method profiles and declared-license/file-list checks for 219 model repositories. Rankings from other benchmarks are kept separate. These are published external results, not evaluations run by Yus.

- [Competitor report](research/yus-competitors.html) — download and open in a browser for filters, explanations and separate benchmark panels.
- [Complete competitor data](research/yus-competitors.json) — ranked configurations, method profiles, provenance and limitations.
- [Ranking CSV](research/yus-competitor-ranking.csv).
- [Competitor source manifest](research/yus-competitor-source-manifest.json).

The inventory distinguishes permissively declared open weights, noncommercial/custom licenses, training-free techniques and availability gaps. It is a dated discovery snapshot, not a guarantee that every existing competitor is included or that every training recipe is reproducible.

## Deeper research and proposed experiments

- [Research agenda](research/yus-research-agenda.html) — eight evidence notes and twelve falsifiable experiments, with controls, success criteria, stopping rules and prior art.
- [Structured agenda and source manifest](research/yus-research-agenda.json).
- [Synthetic arithmetic examples](research/yus-numerical-checks.json) and [reproduction script](research/yus-numerical-checks.py).

The agenda audits reading layout, compact-reader initialization, selective computation, training-data quality, candidate reuse, uncertainty and compression. It records the research-stage proposals; initial pretrained-baseline experiments are now being recorded separately under `benchmarks/results`. The arithmetic examples are not model benchmarks or evidence of a trained-model improvement.

The initial research was assembled on 31 October 2026. Research snapshots contain no upstream model weights or copied upstream implementation. The separately saved trained banking head is original fitted output and requires the pinned pretrained encoder. No claim is made that Yus outperforms Laya or Jev.

The [deeper evidence review](research/YUS_DEEP_RESEARCH_V2.md) connects fifteen primary papers to post-outcome rejection diagnostics. It proposes cheap confidence controls, a disposable training projector and vocabulary codebooks that preserve transformer depth. Diagnostic swaps and byte estimates are hypothesis evidence, not a newly validated model improvement.

The [two-score gate diagnostic](benchmarks/GATE_DIAGNOSTIC_V1.md) keeps hybrid predictions fixed and compares cosine familiarity with raw logit margin. Margin gives small supported-input gains but raises CLINC unsupported false acceptance to about 25%; it fails as a standalone replacement. This retrospective result leaves the current gate and default model unchanged.

The [four-arm projector ablation](benchmarks/PROJECTOR_V1.md) uses a newly reserved synthetic Bitext open-set task. Projected hybrid improves accepted-correct coverage 95.12%→95.76% but increases unknown acceptance 4.51%→5.94%, failing the frozen noninferiority bound. All exports retain 22.72M parameters; no default promotion or compression. Shared-host timing is observational, and the synthetic result does not establish natural-user accuracy.
