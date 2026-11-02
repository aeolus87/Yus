# Sentences versus named capability facts

The researcher and independent verifier were consulted before construction. The source-only comparison is complete. **For these two fixed serializers, concise sentences fit the existing input budget substantially more often than full named-fact JSON. Neither format is activated in the runtime.**

- Sentences: 33 of 58 definitions qualify, covering 40 of 81 matched occurrences and 6 of 36 complete menus.
- Named JSON: 6 of 58 definitions qualify, covering 6 matched occurrences and 2 complete menus.
- Both formats qualify on 6 definitions; sentences alone on 27; JSON alone on none; neither on 25.
- All 110 original options remain in menu accounting, including 29 without an eligible native match. A menu needs every option qualified.

Both formats contain the exact same ordered fact values. JSON additionally serializes readable names and roles whose meaning is already explicit in those values. We count its keys, punctuation and escaping too. This isolates the cost of this particular packaging; it does not compare every possible structured encoding or prove that models understand sentences better.

For example, `Add two integer inputs and return their sum.` takes 11 pinned-tokenizer tokens including special tokens. The named JSON carrying that same fact takes 43. Across all 58 definitions, median counts are 44 versus 145.5. The limit remains 48, and nothing is truncated.

## Preservation and exclusions

Independent review covered all 58 source definitions, 221 fields, 269 critical facts and 1,919 normalized source leaves. Both formats receive 56 semantic passes, one failure and one unresolved result. Contract 049 fails because three default values are incorrectly linked to a date fact. Contract 058 retains ambiguity about checking versus changing stock. Neither qualifies, even if its rendered input could fit. Unknown format/language domains remain explicitly unknown, not unrestricted or automatically unsupported in every possible query.

The first draft copied too much schema narration and repeated types. Researcher and verifier rejected it before any token measurement. One source-only correction consolidated equivalent facts, removed wire-name boilerplate and justified readiness-only bindings. All first-draft artifacts and reviews remain. No length feedback reached the curator, and no second correction was used to rescue coverage.

## Decision

Keep the structured ledger as an offline audit/provenance record. Prefer the qualified sentence subset over this full JSON serialization for the current 48-token encoder interface, without promoting either to runtime. Do not rerun the same six complete menus: they are the same six covered by the earlier rule.

The important long examples remain unresolved as an input-coverage problem: forest fits at 48 sentence tokens, but weather uses 138 and EcoIndex 109. Forest's full menus still contain unqualified members. These numbers do not establish that all faithful shorter representations are impossible.

Before another model experiment, freeze an input-interface and fresh-source qualification plan that honestly handles complex tool definitions, typed capabilities, unknowns, overflow and complete menus. Any new structured reader or query extractor changes the system and needs its own evaluation and cost accounting. No budget relaxation or new architecture is selected here.

## Evidence and reproduction

`protocol.json` and `implementation-review.json` precede curation. `curation-seal-01.json` and `curation-seal-02.json` preserve both drafts. `finalsemantic-review-02.json` binds the final ledger and records each semantic verdict. `semantic-seal.json` freezes those inputs before `measure.py` performs tokenizer-only accounting. `measurement-verification.json` independently reproduces all 116 serialized inputs, token IDs and counts, readiness accounts and original-menu coverage.

The actual tokenizer is pinned MiniLM uncased WordPiece. No encoder weights or forward pass were used. Uncasing can erase literal distinctions even though no unknown tokens occurred; text-level review and token counts are not proof of encoder comprehension. Overlong inputs were preserved, including the tokenizer warning, and never sent to a model. No accuracy, refusal, speed or generalization claim follows. Legacy model, labels and splits remain unchanged.

Primary sources informing the preservation protocol: [JSON Schema validation](https://json-schema.org/draft/2020-12/json-schema-validation), [SGD schema representation](https://github.com/google-research-datasets/dstc8-schema-guided-dialogue), and [BERT tokenizer documentation](https://huggingface.co/docs/transformers/model_doc/bert#transformers.BertTokenizer). These define constraints and tokenizer behavior; our local measurements support the comparison results.
