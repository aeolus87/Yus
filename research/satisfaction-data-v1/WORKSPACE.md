# Model-free data workspace

This workspace prepares and reviews training examples. It does not train, load model weights or score requests. Keep the original model environment unchanged.

Create or reuse the separate local environment:

```sh
uv venv .venv-data-review --python 3.14
.venv-data-review/bin/python scripts/data_workspace.py doctor
```

The environment uses only Python's standard library and needs no Python dependencies. `environment.json` records the observed Python and native-language tool versions. Native fixture checks also use Node, Go and Rust; missing or incompatible runtimes must be reported, never replaced silently by a Python simulation. Compile only reviewed local pure wrappers in temporary directories. Native fixture execution is evidence for concrete inputs, not proof of every natural-language label.

After independent source review, two answer-blinded label reviews and adjudication compile `cases.json`, run:

```sh
.venv-data-review/bin/python scripts/data_workspace.py audit \
  --data research/satisfaction-data-v1/cases.json \
  --output research/satisfaction-data-v1/mechanical-audit.json
```

The audit is offline and checks complete menus, valid-set/state consistency, provenance fields, duplicate requests and source-component/operation separation. Unknown examples must remain in `unknown_review`, outside supervised partitions. It deliberately never certifies semantic truth or marks the corpus training-ready. Its output is exclusive so an existing audit is not silently overwritten.

Source descriptions and owned wrapper contracts are fixed before requests. Review packets hide the author's proposed answers. Preserve all disagreements, unknowns and factual corrections. The historical owner rule allowing an explicitly requested independent subgoal remains intact; this seed focuses on atomic requests, with output-role/shape/count requirements on that operation.

Existing benchmark failures motivate the training examples but cannot serve as fresh confirmation. Original protected held-out requests stay unopened. A small qualification seed does not establish adequate training scale, natural-user coverage, model input fit or accuracy. Those require a separately reviewed training and evaluation plan.
