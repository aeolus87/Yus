# Model-free data workspace

This workspace prepares and reviews training examples. It does not train, load model weights or score requests. Keep the original model environment unchanged.

Create or reuse the separate local environment:

```sh
uv venv .venv-data-review --python 3.14.6
.venv-data-review/bin/python scripts/data_workspace.py doctor
```

The environment uses only Python's standard library and needs no Python dependencies. `environment.json` records the observed Python and native-language tool versions. Python is pinned to 3.14.6 here. Native runtimes are an audited host snapshot, not automatically installed or locked; on another host, rerun doctor and review version differences before accepting new execution evidence. This is not a bitwise reproducibility guarantee. Native fixture checks also use Node, Go and Rust; missing or incompatible runtimes must be reported, never replaced silently by a Python simulation. Compile only reviewed local pure wrappers in temporary directories. Native fixture execution is evidence for concrete inputs, not proof of every natural-language label.

After independent source review, two answer-blinded label reviews and adjudication compile `cases.json`, run:

```sh
.venv-data-review/bin/python scripts/data_workspace.py audit \
  --data research/satisfaction-data-v1/cases.json \
  --output research/satisfaction-data-v1/mechanical-audit.json
```

The audit is offline and checks complete menus, valid-set/state consistency, provenance fields, duplicate requests and source-component/operation separation. Unknown examples must remain outside supervised partitions. The four prospective uncertainty probes stay in `probe_review` even if review resolves one as supported or unsupported; do not force an unknown label. Other unresolved attempts belong in `unknown_review`. It deliberately never certifies semantic truth or marks the corpus training-ready. Its output is exclusive so an existing audit is not silently overwritten.

Source descriptions and owned wrapper contracts are fixed before requests. Review packets hide the author's proposed answers. Preserve all disagreements, unknowns and factual corrections. The historical owner rule allowing an explicitly requested independent subgoal remains intact; this seed focuses on atomic requests, with output-role/shape/count requirements on that operation.

Existing benchmark failures motivate the training examples but cannot serve as fresh confirmation. Original protected held-out requests stay unopened. A small qualification seed does not establish adequate training scale, natural-user coverage, model input fit or accuracy. Those require a separately reviewed training and evaluation plan.

The JSONL export separates `input`, `target` and `metadata`. Future encoder features use only the request and tool text; IDs are routing keys, not semantic features. Reviewer explanations, source references, categories and target labels must never become extra input text.
