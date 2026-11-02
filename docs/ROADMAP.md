# Yus roadmap

3 November 2026. The current status and single active milestone live in [project.json](project.json). This document defines the gates; [BLUEPRINT.md](BLUEPRINT.md) defines the system. Model experiments remain paused at the user's request.

## Direction

The user confirmed the first product: choose among supplied tool descriptions, or refuse. The reviewed v1 contract is an English request and 2–8 supplied tools, returning an offered ID or explicit refusal; see [CONTRACT.md](CONTRACT.md). M2 must qualify the actual benchmark sources and labels. Fixed banking classification, argument generation, chat and broader decision tasks are outside this first product.

The goal still includes usefulness, reliability, size and speed. We will measure all four. We will qualify the task and quality evidence before compressing or adding mechanisms. No experiment can promise universal absence of tradeoffs.

## M0 — Reconcile the project

Done when the root README points to one roadmap, blueprint and state record; historical plans are no longer active guidance; model identities and cohort differences are explicit. Preserve scientific records and local weights. This cleanup does not claim a model improvement.

## M1 — Lock one product and benchmark contract

M1 is complete under [the independent review](m1-review.json). Its [human guide](CONTRACT.md) and [exact specification](benchmark-contract.json) cover:

- A specific first user and workflow, with examples of the actual jobs Yus should help with.
- Complete input/output semantics, supported language and menu sizes, long-text and unknown-evidence behavior.
- Literal capability labels, mandatory output constraints, multiple-valid options and the existing independently requested-subgoal rule. Resolve ambiguous policy cases before using them as supervision.
- The primary useful-correct acceptance metric, separate wrong-supported and unsupported acceptance, and refusal costs. Select numeric quality targets prospectively; tiny-pilot counts are not release targets.
- Evaluation sample size and source-cluster rationale, split/near-clone rules, uncertainty reporting and a protected confirmation reservation.
- One named unchanged comparator, hardware, weight/RSS budgets, warm/first-use/launch timing definitions and an experiment budget.

Exit: a coherent, reviewed contract with no unresolved issue that could change labels or the winning criterion. Do not collect another bulk corpus or train another model to avoid making this decision.

## M2 — Qualify representative evaluation data

M2 begins with the contract’s first bounded source-qualification batch; full target quotas are not a claim that data exists. Current activity and collection status are recorded in project.json.

Use realistic tool contracts and ordinary requests alongside hard near-misses. Preserve complete information and complete valid-option sets. Verify sources, licensing and reviewer independence. Keep unknown labels separate. Split connected operations/source families before scoring and disclose shared templates.

The existing 96-case controlled wrapper seed is useful construction evidence. It is not automatically the product benchmark or a fresh final test. Its four guarantee probes and old protected cohorts do not become negative training labels or convenient tuning sets.

Exit: fixed data, justified denominators, independent semantic review, input-fit qualification and a reserved confirmation procedure. Explain what the data does not cover.

## M3 — Establish one unchanged baseline

Run the contract's comparator once under the same input, decision and resource rules that candidates will face. Preserve raw outcomes and timing trials. Report useful answers, wrong answers and refusals together, with source-family counts.

Exit: one reproducible baseline report and a concrete failure analysis. If inputs or labels are inadequate, return to that milestone with a recorded reason. Do not use baseline failures as an automatic invitation to try a panel of models.

## M4 — One justified model experiment

If the unchanged baseline already meets product quality, it may be retained without training. Otherwise choose one hypothesis from its failures. Use one short experiment card containing initialization, objective, data, fixed budget, comparison and stop rules. Researcher and independent verifier resolve consequential concerns before execution; use only the agents needed for that decision.

Reuse qualified loader, scoring and measurement components. Avoid another bespoke framework or duplicate documentation stack. Git retains drafts; freeze final executable inputs and record material amendments. No automatic sweep, retry, additional steps, threshold rescue or checkpoint choice after failure.

Exit: a useful-answer gain that also meets the contract's error/refusal requirements, with unchanged or explicitly accounted serving costs. A fitting gain alone fails this gate. A failed experiment closes with evidence and an explicit next decision.

## M5 — Confirm quality and qualify cost

Use the reserved source groups only under the frozen confirmation procedure, without selecting methods on their outcomes. Report uncertainty appropriate to the cluster structure. Confirm ordinary requests, near-misses and menu changes.

Measure full-handler warm cost, model-ready first use, launch-to-first, memory, artifact/dependency bytes and changed/evicted menus. Existing reference targets remain 100 MB weights, 1 GB serving RSS, 20 ms warm p95 and 100 ms model-ready first-use p95; they are not achieved guarantees. Any prospective target amendment must be explicit, never a silent rescue.

Exit: sufficient confirmation and all agreed resource gates. Further compression or startup optimization is a separate, matched change with regression checks, not bundled into a quality experiment.

## M6 — Package something useful

Version the supported API, input limits, model/profile pair, installation, examples and limitations. Confirm a clean setup and model-card claims. Keep runtime selection separate from action execution. Preserve license attribution.

Exit: a usable package backed by its benchmark and resource evidence. The repo remains private until public release is explicitly authorized. Competitor rankings, traffic and GitHub stars do not substitute for product usefulness.

## Work discipline

One active milestone and at most one model experiment at a time. Every work item must name its milestone, intended result and stop condition. A new idea goes into the relevant future gate only if it addresses an observed problem; it does not immediately become another method branch. Reviews are proportionate to the decision. Status changes update project.json, not a new competing “next step” document.
