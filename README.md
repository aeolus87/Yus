# Yus

Research toward smaller, efficient AI decision models.

Yus explores whether models that choose among supplied answers can use less storage and memory while retaining reliable decisions across unfamiliar tasks.

## Status

Research stage. No trained model, inference library, or verified performance improvement is available yet. Published measurements in the notes belong to their original authors and have not been independently reproduced here.

## Current research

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

The agenda audits reading layout, compact-reader initialization, selective computation, training-data quality, candidate reuse, uncertainty and compression. All Yus model experiments remain proposed. The arithmetic examples are not model benchmarks or evidence of a trained-model improvement.

The initial research was assembled on 31 October 2026. It contains no model weights or copied upstream implementation. No claim is made that Yus outperforms Laya or Jev.
