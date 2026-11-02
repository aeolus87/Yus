# Yus technical blueprint

3 November 2026. This is a design boundary for the roadmap, not approval for a new architecture or model run. Current state and checkpoint identities are in [project.json](project.json).

## Product boundary

The first job is confirmed by the user: choose among supplied tool descriptions, or refuse. The detailed v1 input, label and benchmark contract is reviewed in [CONTRACT.md](CONTRACT.md); exact gates and quotas are in [benchmark-contract.json](benchmark-contract.json).

V1 input: an English request plus 2–8 complete tool/action descriptions and opaque IDs. V1 output: one offered ID or explicit refusal, with a reason. Yus does not execute actions, invent tools, generate call arguments or silently add unclaimed capabilities.

A tool must support the requested operation and its mandatory output role, shape and count. Missing call details that can be asked for later are different from missing capabilities. When a request explicitly asks independent subgoals, preserve the owner's rule allowing an option that independently achieves a requested subgoal. Do not turn that into permission to ignore a mandatory constraint on one output. Ambiguous multi-goal examples require adjudication.

Several offered tools may be valid; the evaluation target is the complete valid set. A chosen member can be correct. Known unsupported, insufficient evidence, invalid input and score ties are distinct conditions; do not merge uncertain labels into known-none supervision.

M1 defines these semantics and representative workflows. M2 must still qualify actual data and feasibility; the present wrapper examples do not establish broad real-world applicability.

## Serving path

```text
Request + offered IDs and complete tool texts
    -> validate input and full-text budget
    -> encode/score with one explicitly named model
    -> apply that model's frozen selection/refusal profile
    -> offered ID or refusal + reason
```

IDs are routing keys, not semantic text features. Labels, reviewer explanations, source anchors, categories and other audit metadata never enter model input. Reject overflow explicitly; do not truncate away qualifiers. A one-vector encoder remains the current comparison implementation, not a claim that it is the winning architecture.

A model, tokenizer, input format and refusal profile are one versioned unit. Profiles cannot move between stock, banking-trained, joint or satisfaction models just because their tensor shapes match. Cache keys include the actual model/preprocessing and exact tool text; ID reuse must not retain a stale vector. Include validation, tokenization, scoring, policy and serialization in handler timing.

Existing implementation locations:

- `src/yus/runtime.py`: maintained experimental public router, with its original 48-token option limit.
- `src/yus/fresh256_runtime.py`: separate raw-text 256-token research wrapper. It does not change the public limit or validate arbitrary long tools.
- `src/yus/satisfaction_training.py`: frozen implementation of one rejected study; not a reusable authorization to repeat it.
- `src/yus/run_history.py` and `dashboard_server.py`: public-safe summaries and persistence, not model-selection authority.

Do not reorganize these frozen modules merely to make the tree prettier. Extract shared components only for a concrete qualified use, preserving replay and compatibility.

## Offline learning and evaluation path

```text
Source contracts + provenance
    -> freeze grouping and input descriptions
    -> requests + two independent complete-set judgments
    -> resolve disagreements; preserve unknowns
    -> separate fitting / calibration / development / confirmation
    -> one frozen experiment card and executable configuration
    -> unchanged baseline + one candidate
    -> saved raw results + independent replay
    -> roadmap gate decision
```

Only fitting data supplies gradients or training choices. Calibration supplies its declared policy once; development diagnoses the candidate once under that policy. Confirmation is reserved until its gate. Do not silently promote a previously inspected cohort back into a fresh test. Record source/component dependence and template reuse rather than treating every request as independent.

Use request-level exports with physically separate `input`, `target` and `metadata`. Existing qualified examples use this form. Model training consumes only request/tool text and the declared targets. A training trace must establish real tensor changes, finite calculations, fixed exposure and fresh-reload equivalence; those engineering facts do not establish useful generalization.

Keep quality and cost visible separately. The primary quality view shows correct accepted / supported, wrong accepted / supported, unsupported accepted / unsupported, refused supported, and forced-choice accuracy. Always show denominators and cohort identity. Training fit, development, fixed banking labels and arbitrary tool routing are separate measurements.

## Artifact and authority boundaries

- `README.md`: navigation and a brief current-state explanation.
- `docs/project.json`: the single mutable project-state and milestone record.
- `docs/ROADMAP.md`: gate definitions and work order.
- `docs/BLUEPRINT.md`: component responsibilities and interfaces.
- `research/`, `benchmarks/`, historical scripts: source and result evidence, not active task instructions.
- `benchmarks/runs/`: local checkpoints, runtime files and outputs; preserve explicit lineage and protected data.
- `site/`: presentation. Its chronology and cached status cannot overrule project.json or a frozen result.

Every named model gets a registry entry with task, input convention, origin and status. “Our model” alone is insufficient identification. The latest candidate is rejected; no qualified product default exists.

## Changes and cleanup

Planning, documentation and reversible software fixes can proceed during the pause. No model loading/scoring, optimizer steps or protected evaluation runs until the user clearly resumes experiments and the relevant gate is ready.

Keep scientific bytes and paths stable. Do not delete sources, manifests, licenses, selected parents, checkpoint weights, labels, results, SQLite history or owner reviews as “trash.” Generated project caches can be removed. Large-checkpoint pruning requires a concrete dependency/retention inventory first; age or a failed score alone does not establish that a checkpoint is unused.

No new agent fleet, generic framework, parallel experiment panel or research dossier is part of this reset. Future work should produce the smallest reviewable artifact needed to answer its milestone's question.
