# Project reset and cleanup

3 November 2026. Machine-readable details are in [cleanup-record.json](cleanup-record.json).

## Completed

- Replaced the stale root README with a short current entry point.
- Preserved its exact previous bytes in [the archive](archive/README-before-reset-2026-11-03.md) and Git.
- Established [one roadmap](ROADMAP.md), [one technical blueprint](BLUEPRINT.md) and [one mutable state/model registry](project.json).
- Marked the entire research directory as historical evidence through its index. Old agendas, NEXT, DECISION and proposal files no longer govern the project.
- Added concise repo-wide agent guidance, with a Cursor rule pointing to the same guidance. It preserves the pause, current milestone and scientific records.
- Removed six generated cache directories, totaling 2,444,936 bytes. These are reproducible Python/pytest caches, not experimental evidence.

## Deliberately preserved

Research snapshots, licenses, protocols, drafts referenced by hashes, labels, outputs, verification records and checkpoint paths stay unchanged. Moving or rewriting them to make the folder tree look tidy could break replay. Older runnable scripts remain historical code, not an active backlog.

The local benchmarks directory is about 14 GB. The largest areas observed were `benchmarks/runs/adequacy-v1` (about 8.7 GiB) and `benchmarks/runs/projector-v1` (about 1.4 GiB). These are audit candidates, not approved trash. No model weights, datasets, environments, SQLite history or owner reviews were deleted.

## Follow-up storage cleanup, when selected

Before pruning a large checkpoint, inventory parent/child references, selected exports, reproduction paths and protected data. Classify it as keep, archive or safely reproducible intermediate. Preserve one exact retained parent for every runnable lineage plus source/result metadata. Make the proposed path list and expected reclaimed bytes reviewable before any irreversible deletion. Failed scores and old timestamps alone do not establish that a checkpoint is unused.

## Preventing plan drift

Every future task should name its current milestone. Status changes update project.json. A historical recommendation may be cited as evidence but cannot silently start a new branch. New experiments need a specific hypothesis, fixed budget and frozen evaluation; a failed result does not trigger an automatic method sweep.

The reset itself runs no tokenizer, model, optimizer or benchmark. Model experiments remain paused. The first-product choice was provisional during the reset. The user subsequently confirmed tool selection or refusal. M1 later completed under `m1-review.json`; the current phase is recorded only in project.json.
