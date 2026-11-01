# Applicability data qualification: source conversion needs repair

1 November 2026. **The proposed automatic source conversion does not qualify for training.** We completed the next prerequisite from the reliability research: pinned public sources, built 40 source-unit attempts, obtained an independent blind AI review, compared exact valid-action sets, and preserved a corrected seed. No model was trained, downloaded or scored, and the existing 300-case confirmation remained untouched.

## Result

Forty semantic attempts were retained: 20 first-user intent introductions from SGD across eight services, and 20 distinct When2Call source IDs. These are a deterministic convenience/stratified feasibility sample, not representative deployment trials. SGD and When2Call have different annotation purposes; their native labels are not assumed to be Yus action-applicability gold.

- 33 attempts were eligible for full pair-target comparison. Native converted labels agreed with blind valid-action sets on **29/33 = 87.88%**, below the proposed 90% feasibility threshold.
- Three of the original 40 had insufficiently specified outcomes/context. This passes the proposed <=4/40 context screen.
- Two requests were outside English scope despite using Latin letters. Two further requests involved unresolved multi-step/composition semantics. These seven were quarantined, not silently refilled.
- Two eligible English requests had multiple valid actions. They remain in the exact-set denominator. Dropping them would produce an optimistic 29/31 = 93.55%, but that cannot rescue qualification of binary pair targets: the other valid action would otherwise be mislabeled negative.
- By source: SGD **18/19** eligible exact-set agreement; When2Call **11/14**. These tiny strata do not qualify a larger corpus or establish human-level label accuracy.

The 90% and context screens were proposed in the preceding research. Operational eligibility details were clarified after the blind review; the conservative exact-set interpretation retains multiple-valid cases. This was not a fully preregistered statistical experiment. No neural outcomes or model-based sampling were used, and no population reliability guarantee is claimed.

## Concrete conversion conflicts

**Search is not the same requested outcome as booking.** One SGD user asks to get a round-trip flight booked. Native dialogue state says SearchRoundtrip, while the menu also describes reservation. The blind reviewer selected reservation; root and the independent verifier retained that interpretation. A dialogue's current fulfillment stage can differ from the outcome a standalone request asks for, even on the first user turn. This does not establish that the upstream dialogue annotation is wrong for its own task.

**Removing the intended tool does not necessarily remove the capability.** A When2Call cannot-answer request asks whether a product was restocked in particular sizes. The intended inventory tool is absent, but another offered description explicitly includes color/size availability. Its native cannot-answer label cannot be copied directly into Yus NONE truth. Another two English requests similarly have two descriptions covering availability; one positive target is not an exhaustive set of compatible actions.

**Missing arguments are different from absent capability.** A request can still identify a valid action while lacking dates, account identifiers or another argument that could be clarified. Blind review kept this distinction. Conversely, “I need a bus” does not determine whether the requested outcome is discovery, ticket purchase or something else. Composite requests were quarantined rather than arbitrarily converted into single-action NONE.

## Deliverables

- [Corrected 33-unit seed](challenges/applicability-v1-reviewed-seed.json): exact requests/descriptions, opaque action IDs, full `valid_option_ids` sets, source lineage, and seven quarantined records with reasons. Five eligible requests have no valid action; two have multiple valid actions. Labels are **provisional AI review**, not human gold. Correcting this seed does not reverse the original failed conversion gate.
- [Original source attempts](challenges/applicability-v1-feasibility-source.json): native context/schema/targets retained separately from runtime-visible input, pinned revisions, source licensing and all upstream structural rejection records.
- [Independent verification](../research/applicability-v1/INDEPENDENT_VERIFICATION.md), [machine verdict](../research/applicability-v1/independent-verdict.json), [root assessment](../research/applicability-v1/assessment.json), opaque packet, locked blind judgments and original-draft archive.
- Rebuild source packet with `uv run --no-sync python -m yus.applicability_data` after acquiring the checksum-pinned local files listed in the manifest. Recompute the label comparison with `uv run --no-sync python -m yus.applicability_assessment`. Neither command loads model weights. Bulk upstream files stay locally cached and git-ignored; the repository keeps selected source evidence, URLs, hashes and licenses.

## Mechanical amendment and provenance

The initial construction used a draft selector, then a v2 selector matching first-user introductions and 2–8 actions. Root found v2 had omitted the known English and token-length constraints. V2 included a non-English request and overlength records; it was never qualified. We preserved its packet, source attempts, code and blind review.

The explicit v3 mechanical amendment applies to all upstream candidates before the same deterministic sample: reject non-Latin letters, requests over 128 tokenizer tokens/2048 characters, actions over 48 tokens/2048 characters, duplicate normalized action text, and context-limit violations including role prefixes. It does not use semantic agreement to filter candidates. There were 1,203 structurally rejected upstream rows, with overlapping reason categories recorded. Twenty-two exact unchanged judgments were reused, and 18 new/changed records were reviewed blind. No further sample replacement followed the semantic review.

Root independently checked all final 40 against the runtime contract. Maximum raw request/action lengths are 120/48 tokens; role-prefixed lengths 122/50; maximum complete prefixed pair length 153, below the 256-token encoder limit. No truncation or inference occurred. The Latin-script proxy is not an English detector; the two residual Indonesian requests were identified by semantic review and quarantined.

SGD revision: `e852981ae34990f4358979625854259302feaa78`, CC BY-SA 4.0. When2Call source revision: `0582f7749df63a96fdc3070932e83e72396ace53`, pinned dataset metadata declares CC BY 4.0; BFCL lineage is retained. This distinguishes dataset metadata from the repository's separate code license. No downstream-weight licensing conclusion is asserted.

## Next milestone

Build a larger, explicitly annotated **full valid-action-set corpus**, with unavailable actions, missing arguments, workflow-stage differences and ambiguity distinguished. Preserve source/API families and all descendants as split groups. The corrected seed supplies examples of the required conversion rules, not enough training/calibration/held-family evidence by itself.

Only after that corpus is qualified should the already proposed role-marked shared-MiniLM BCE test run. No experiment on 31–33 repeated seed units is substituted for a meaningful generalization test, and no fallback model or new architecture was started. The current runtime, profile, parameters and measured accuracy remain unchanged.
