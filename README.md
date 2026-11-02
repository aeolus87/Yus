# Yus

A research project toward compact, fast and reliable local decisions.

**Model experiments are paused. No candidate is a qualified release.** M1 has established the product and benchmark contract. The active milestone is qualifying representative evaluation data; collection has not started.

Start here:

- [Roadmap](docs/ROADMAP.md): the order of work and what must be true before advancing.
- [Product and benchmark contract](docs/CONTRACT.md): the reviewed v1 workflow, labels, quotas and pass/fail criteria.
- [Technical blueprint](docs/BLUEPRINT.md): product boundaries, system components and evaluation responsibilities.
- [Current state and model registry](docs/project.json): the single status record, active milestone and named checkpoints.
- [Cleanup and preservation record](docs/CLEANUP.md): what was simplified, what remains historical and what is protected.

The user-confirmed first job is **choose among supplied tool descriptions, or refuse**. The reviewed v1 contract scopes this to English requests and 2–8 supplied tools, with explicit information limits and evaluation gates. M2 must qualify the actual source groups and labels before any benchmark run. Banking classification and broader decision tasks stay outside this first product.

## Where we actually are

The latest candidate, **Yus satisfaction v1**, completed 128 training steps on 64 fitting requests. On a separate 16-case development set, useful accepted answers fell from 4/8 to 3/8 while unsupported acceptance fell from 2/8 to 0/8. It failed advancement. First-use latency also missed its target. See the [closed experiment](research/satisfaction-training-v1/README.md).

There is no meaningful single “Yus accuracy” across all historical studies. The banking specialist's 91.70%, older three-way tool tests and this latest pilot have different tasks and denominators. Exact model identities and scopes are in the registry.

## Working software

- [Experimental router API and local demo](docs/runtime-options.md). It routes text and never executes an action; its historical quality checks failed. The maintained demo and longer-input research wrappers have different token limits and profiles.
- [Data review workspace](research/satisfaction-data-v1/WORKSPACE.md). The reviewed seed is small, provisional AI-labeled evidence, not an adequate general benchmark by itself.
- [Site and SQLite history operations](site/README.md). The journey is historical; the current plan takes precedence.

```sh
uv run --no-sync python -m yus.dashboard_server --port 8788
```

Project planning and software fixes may continue during the pause. Model loading/scoring, optimization and new benchmark consumption remain paused until the user clearly resumes them and the relevant milestone is ready.

Historical reports, sources, rejected candidates and checkpoints are preserved. See [research archive guidance](research/README.md) and the [previous README](docs/archive/README-before-reset-2026-11-03.md). Old next-step recommendations do not form an active backlog.

Repository: private `aeolus87/Yus`. Preserve aeolus87 commit identity; do not publish or switch accounts implicitly.
