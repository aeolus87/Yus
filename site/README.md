# Yus research journey

The current plan is at `/plan.html`, rendered from the public-safe `/api/project-plan` view of `docs/project.json`. The roadmap and blueprint in `docs/` govern active work. Journey chapters and this older source index are historical evidence, not the next task list. Model experiments are currently paused.

The Yus research journey plus a small SQLite-backed pipeline-history dashboard. No frontend build step, model inference, analytics, remote font requests or account credentials. The walkthrough uses explanatory examples; the dashboard reads actual saved run summaries.

## Preview locally

From the repository root:

```sh
uv run --no-sync python -m yus.dashboard_server --port 8788
```

Open http://127.0.0.1:8788 for the journey, or http://127.0.0.1:8788/runs.html for the dashboard. The server binds only to loopback and serves the site directory plus curated read-only JSON endpoints. It does not serve the repository, SQLite file or model weights.

## Temporary public preview

In another terminal, with Cloudflare's `cloudflared` installed:

```sh
cloudflared tunnel --url http://127.0.0.1:8788 --no-autoupdate
```

Use the HTTPS `trycloudflare.com` URL printed by the command. This is an accountless temporary quick tunnel. Its address changes on restart and it lasts only while the server, tunnel and computer remain available. No DNS, account configuration or permanent hosting is required.

Current temporary preview: https://pointer-departmental-legends-cherry.trycloudflare.com/runs.html

The earlier middle-word-referring-charging quick-tunnel address expired. Restarting a quick tunnel produces a new address; the history database stays on disk independently of the URL.

## Source milestones

Public prose is curated from these repository reports. Raw corpus text, weights and internal filesystem paths are deliberately absent from the page.

- `README.md`, `benchmarks/TRAINED_BASELINE.md`: initial compact fixed-label baseline, 2,641/2,880 banking requests.
- `benchmarks/RELIABILITY_V1.md`: limitations beyond clean accuracy.
- `benchmarks/COMPRESSION_V1.md`: six recipes, three seeds each; smaller checkpoints fail quality requirements.
- `benchmarks/ADEQUACY_V1.md`, `benchmarks/HYBRID_CONFIRMATION_V1.md`, `benchmarks/GATE_DIAGNOSTIC_V1.md`: training, rejection and retention tradeoffs.
- `benchmarks/TEACHER_QUALIFICATION_V1.md`: pair discrimination improvements, failed music retention and semantic review.
- `benchmarks/MUSIC_REFERENCE_V1.md`: reference-sensitive failures and duration/timer confusion hypothesis.
- `benchmarks/OPERATION_REPAIR_V1.md`: preserved execution failure, no repair efficacy result.
- `benchmarks/OPERATION_REPAIR_V2.md`, `research/YUS_OPERATION_REPAIR_V2_INTERPRETATION.md`: narrow gains, failed screen, shared weather losses, verification and the original crossed-reference proposal.

- `benchmarks/CROSSED_REFERENCE_V1.md`: completed frozen-model crossed-reference diagnostic, all four query/reference conditions, class-specific regressions and exact independent replay.

These panels have different tasks and denominators. They are not an overall accuracy trajectory. Authored labels are provisional; no competitor superiority, production readiness or general reliability is claimed.

## Design and verification

Responsive native HTML/CSS/JS, self-hosted open-license fonts, native details/summary chapters, labeled radio controls, visible focus, skip navigation, reduced-motion behavior and complete core content without JavaScript. Console-inspired Hallmark palette; self-hosted Host Grotesk and Atkinson Hyperlegible Mono remove runtime external dependencies. Fonts are locally bundled; there are no remote font requests. Font licenses are included in `fonts/`. The public `evidence.html` index adds measurement definitions and source-report titles.

Screenshots in `.hallmark/shots/` cover 1280, 1440 and 1920 desktop folds and full 1440/375 layouts. Automated browser checks additionally cover 320, 375, 800, 1280 and 1920 widths, eight chapter controls, example selection, keyboard activation, no-script content and public title.

Hallmark lint was run with its render tier. All spacing, label, wrapping and control findings were corrected. Remaining automated word-budget findings count collapsed native details as visible and count the separate evidence aside as hero prose; they do not match the rendered page. The long-form evidence is intentional for this research roadmap. The hero whitespace heuristic was resolved by the final font/layout pass. Screenshots and fresh-context review are used to assess these findings rather than claiming a clean automated pass. The final fresh-context review returned “ship”; its typography and evidence-traceability findings were both resolved.

The current dashboard and journey integration are versioned in the private aeolus87/Yus repository; the SQLite database and process logs remain local and git-ignored.

## Pipeline history app

The table uses **Run, Type, Status, Started, Duration, Progress, Outcome, Details**. Search and filters operate against SQLite, and each run opens a detail panel with stages, recorded checks, failure reasons, data/config/code fingerprints, cohort-specific measurements and indexing history. Run names are also buttons, so details remain accessible without scrolling to the last column on narrow screens. Polling preserves existing row controls and keyboard focus when nothing changes.

SQLite defaults to `benchmarks/runs/run-history.sqlite3` (override with `--db`). Tables are `runs`, `stages` and append-only `events`; WAL mode and per-operation transactions/connections support concurrent reads/indexing. Saved run reports remain the scientific source of truth; SQLite is a persistent history index. Reimport is idempotent and removing an original source folder does not delete its stored record.

A background indexer scans every two seconds while the server is running, even when the page is closed. The browser refreshes every five seconds. Reusable pipeline folders are discovered automatically from reports/stage markers. Three explicit historical adapters import MiniLM runtime acceptance, tiny-NLI development qualification and the source-label audit. The initial view contains six reusable pipeline attempts plus those three historical records. These are not all experiments ever run in Yus; older studies remain in the journey/evidence index until an explicit adapter is added.

`Smoke passed` means engineering checks succeeded. It is not an accuracy upgrade. Execution-stage completion and scientific qualification remain separate. Legacy timestamps or durations absent from the original evidence display **Not recorded**; file modification times are not used as invented execution times. Index events show when a saved summary was observed, not when a historical experiment ran.

Endpoints: `GET /api/runs` (search/status/type/paging) and `GET /api/runs/<id>`. There are no browser-triggered training, write, delete or arbitrary-file endpoints. Raw prompts/datasets, tracebacks, credentials and local absolute paths are not part of the public payload. The corrected source corpus and protected confirmation data are not read by the app.

Tests cover durable/idempotent indexing, observed-update events, partial JSON writes, SQL parameter handling, missing times, actual historical import and HTTP route restrictions. Browser checks cover search/status filters, opening/closing a successful run, public-tunnel rendering and keyboard focus retention.

The run history opens as a connected workflow, with plain-language steps and a
clickable explanation panel (a dialog on smaller screens). Green means completed,
amber marks a stop, and dashed gray nodes have not run. Zoom and Fit control the
view. Historical experiments show result checks without claiming an execution
order. Original stage names, exact issue examples, fingerprints and SQLite index
events remain available under Technical record. The diagram is read-only.

Verify presentation mappings with `node --test tests/run-flow.test.cjs` and the
Python suite with `uv run --no-sync pytest -q`.

## Owner data review

`/review.html` reviews the 33-example repaired training seed. The main navigation
links to it. Check all independently matching actions, explicitly select None,
or mark unsure; add an optional note and save before moving on. AI suggestions
start hidden, and revealing them is recorded in the saved annotation. Unsure
records do not count as reviewed. Revisions are append-only, bound to the exact
dataset SHA-256, and reject stale-tab overwrites. Download my reviews exports the
current dataset's latest decisions and revision history.

The server creates `benchmarks/runs/run-history.sqlite3.review-key` with mode
0600. This ignored file and the SQLite database must stay local. A personal phone-friendly link has `/review.html?access=<the key>`. The server
validates it, sets a 30-day HttpOnly/Secure/SameSite=Strict review cookie, and
redirects to the clean review URL. Entry secrets are redacted in local server
logs. Legacy fragment links and pasted codes exchange their key for the same
cookie; browser storage is optional. Review API reads/writes/exports require
either the owner Authorization header or the signed cookie. Cookie-only writes
also require a same-origin Origin header. General run history stays read-only. To revoke access,
replace the key file with a fresh random key and restart the dashboard server.
Review endpoints never edit the source dataset, alter qualification or train.
Only the owner should save here; automated checks use separate temporary DBs,
so test annotations never become apparent human review on the real 33 examples.

On phones, review uses a single-column card and a native example dropdown. The
long desktop list stays hidden, grid children can shrink to the viewport width,
and Save/Unsure/Next stay in a bottom bar with safe-area padding. Feedback appears
above that bar. Moving between examples scrolls to the new request. CSS/JS asset
versions in the review page force mobile browsers to fetch the layout update.
