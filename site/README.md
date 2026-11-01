# Yus research journey

A curated, static public-facing explanation of the research through 1 November 2026. No build step, model inference, analytics, remote font requests or account credentials. The walkthrough uses handcrafted explanatory examples, not recorded model predictions.

## Preview locally

From the repository root:

```sh
python3 -m http.server 8788 --bind 127.0.0.1 --directory site
```

Open http://127.0.0.1:8788. Serve only this directory, never the repository root.

## Temporary public preview

In another terminal, with Cloudflare's `cloudflared` installed:

```sh
cloudflared tunnel --url http://127.0.0.1:8788 --no-autoupdate
```

Use the HTTPS `trycloudflare.com` URL printed by the command. This is an accountless temporary quick tunnel. Its address changes on restart and it lasts only while the server, tunnel and computer remain available. No DNS, account configuration or permanent hosting is required.

Preview created for this revision: https://middle-word-referring-charging.trycloudflare.com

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

No git staging, commits or pushes were made for this site.
