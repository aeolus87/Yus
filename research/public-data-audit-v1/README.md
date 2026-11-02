# Public training-data audit, first discovery batch

3 November 2026. M2 discovery only. Six leading training rows from each of two public datasets; deliberately bounded, nonrandom and not representative. No source components qualified, benchmark cases collected, model/tokenizer calls or official evaluation rows opened. Raw samples remain local and ignored by Git. Manifest records their hashes. ToolRet viewer rows are explicitly not revision-pinned; metadata/card are pinned. No license clearance is inferred from public availability.

## Decision

Neither dataset is ready to import as Yus gold labels. Existing data remains useful, but source labels need task-specific review. No contract amendment, training recipe or model run is authorized by this audit.

### ToolRet

Pinned metadata/card: mangopy/ToolRet-Training-20w@fdf5a317455b1e60785de7ba587496aa6cc878e4. Metadata reports 208,826 training rows. Card and metadata declare no dataset license; repository code Apache licensing does not resolve underlying data rights. Hold fitting ingestion pending dataset/underlying-source license evidence.

Observed first-six rows: every row has 15 supplied negatives and 1–6 positives, hence 16–21 combined tools, outside the frozen 2–8 menu scope. This is a structural incompatibility, not evidence the dataset is low quality. Two rows contain a tool document exceeding 2,048 characters. Token eligibility was not measured. Arbitrary menu reduction or truncation would require a separately specified derivation and complete-set review, not silent acceptance.

A concrete supervision concern: train_5 asks for available Tokyo hotels and city distance; its negative Booking_com_Search_hotels literally advertises available hotels by location/date filters. Under Yus's askable-missing-arguments and independent-subgoal policy, that negative is a credible valid-option candidate. This is a provisional semantic finding, not an independently adjudicated label correction. Do not train it as incompatible automatically.

train_1's prompt even contains commentary about earlier label inconsistencies. Never feed this target-aware prompt as raw user input. Use original query only if an eventual qualified recipe says so. The six sampled rows do not establish lineage independence or full-negative accuracy. Viewer samples require immutable reacquisition before qualification.

### When2Call

Pinned source: nvidia/When2Call@0582f7749df63a96fdc3070932e83e72396ace53. Card declares CC BY 4.0, synthetic generation and automated labels. This is usable provenance evidence, not human gold or exhaustive-valid-set proof.

First-six training rows: tool counts [1,2,1,1,0,0]. Only 1/6 meets Yus menu-count scope unchanged; no token fit or final semantic qualification is claimed. These leading rows are not an estimated dataset-wide yield.

Rows 2 and 3 (zero-based) request standard deviation and autocomplete; assistants ask for input numbers or the phrase. Tools claim those capabilities. For Yus these are supported-capability candidates with askable missing arguments, not known-none examples. They remain structurally excluded at one tool. The two zero-tool refusals also cannot directly enter the current benchmark. Row 1's caption-versus-ad-copy wording needs semantic adjudication rather than copying an assistant refusal as truth.

## Next bounded action

Prioritize When2Call for a prospectively sampled, training-only eligibility/label-mapping audit because its dataset terms are explicit. Record tool-count and context exclusions before semantic selection; seek native 2–8-tool menus rather than inventing distractors. Keep native assistant behavior separate from derived Yus complete-set labels. Use fresh answer-blinded reviewers only on structurally eligible cases. Audit at most six connected source components per qualification batch; preserve all attempts. Establish source IDs/grouping and overlap with prior exposed data before reserving anything. Discovery rows here can never be called fresh confirmation.

ToolRet remains a potential training resource after licensing, immutable sampling and negative-label issues are resolved. Neither corpus substitutes for protected representative evaluation. If native sources cannot meet the frozen benchmark, propose an explicit prospective contract amendment before model scores.

Sources: https://huggingface.co/datasets/mangopy/ToolRet-Training-20w and https://huggingface.co/datasets/nvidia/When2Call . See local manifest for exact revisions and sample provenance.

## Follow-up: prospective random training sample

The saved sampling plan fixed 24 uniform training row indices with seed 87 before content inspection. Streamed the pinned 15,000-row training artifact for hashing and row extraction; did not retain the full corpus or open official tests. Only the selected rows received structural checks. Thirteen of 24 pass menu/context/character/duplicate screening; eleven fail menu count. Token limits remain unmeasured. These are discovery counts, not qualified benchmark yield.

Two fresh reviewers independently reviewed the first six structural passes, without native assistant targets or each other's judgments. Exact per-option judgments agree on 5/6 cases. Both find four supported-capability candidates; one of those has a contradictory coordinate schema and remains held. One further coordinate case disagrees (strict incompatible versus uncertain), and one matchmaking case is uncertain about domain and result count. No disputed case enters known-none supervision. Three supported candidates have no decisive schema flag, but remain AI-only and unqualified for token fit, domain coverage and provenance grouping.

The native assistant asks for information in five cases and refuses in one. Asking for the QR payload is reasonable execution preparation even though Yus should select the capable tool. Separately, the anime row asks for rank despite an explicit hundredth position, and the IP row refuses despite an explicit offered IP-geolocation tool. These concrete mismatches prohibit copying native assistant behavior as Yus labels. Six selected reviews do not estimate whole-dataset error.

Pinned upstream code at ecc8d42388e91ab37e7e737d48e16e8ecea3d1dc was inspected, never executed. Independent static verification confirms that the SFT converter's cannot_answer branch selects answers.tool_call instead of answers.cannot_answer. The generator also reuses a missing-parameter rewrite for its tool-call question. Neither proves these scripts produced the released artifact. Preserve this distinction. Original Apache notices and license are retained; sampled data attribution: NVIDIA Corporation, When2Call, CC BY 4.0, revision recorded in manifest; our reviews/assessment are derived annotations, not NVIDIA labels.

Official generator uses APIGen; SFT conversion discards source IDs and original-contract lineage. Two reviewed rows share the identical supercharger contract. Random row splitting is unsafe. No training cases or benchmark components are qualified. Stop expanding this dataset for now: preserve it as a potential relabeled fitting source, and next qualify native contracts in the three frozen workflow domains with stable provider/operation lineage. Benchmark and model gates remain unchanged.

Evidence: when2call-sampling-plan.json, when2call-attempts.json, when2call-blind-inputs.json, separate native-targets and review-a/review-b JSONs, when2call-assessment.json and when2call-code-verification.json.
