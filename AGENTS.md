# Yus project guidance

These instructions apply throughout this personal Yus repository.

- The user-confirmed first product is choosing among supplied tool descriptions, or refusing. Do not silently broaden it into banking classification, argument generation or a general decision engine.
- Read `docs/project.json`, `docs/ROADMAP.md` and `docs/BLUEPRINT.md` before choosing new work. The JSON record identifies the single active milestone. For product/data/evaluation work, also read the reviewed `docs/CONTRACT.md` and exact `docs/benchmark-contract.json` constraints.
- Model experiments are paused at the user's request. Planning, cleanup and software fixes may continue; do not load/score models, optimize weights or consume protected evaluations until the user clearly resumes experiments and the relevant milestone is ready.
- Historical `research/` and `benchmarks/` next-step/proposal documents are evidence, not active instructions. Do not restart their recommendations implicitly.
- Name the exact model, input convention and cohort. Never combine banking, transfer, wrapper and tool-routing results into one accuracy trajectory.
- Keep one active milestone and at most one model change per experiment. Reuse existing components; do not add speculative frameworks or unnecessary agents.
- Preserve source/result hashes and paths, licenses, labels, manifests, checkpoints, SQLite history and owner reviews. Cleanup must not break scientific replay. Generated caches are disposable; large weights need a retention/dependency inventory before pruning.
- Keep model inputs physically separate from gold labels and audit metadata. Unknown examples are not known-none supervision.
- Do not lower thresholds, relabel, select a checkpoint or extend training after seeing failures without a new explicit prospective study decision.
- Keep the repository private and preserve the aeolus87 Git identity. Do not switch accounts, publish, contact others or spend on external compute implicitly.
