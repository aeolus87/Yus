# Experimental runtime-choice router

Yus can now make an actual local model decision over 2–8 choices supplied by the caller. Choices and their IDs can change between requests without retraining. This uses the existing pinned 22.7M-parameter MiniLM encoder, not a new trained model or the fixed banking head. It only routes text; it never executes the selected action.

**Status: working experimental API; quality acceptance failed.** On the frozen AI-authored commerce pack, it ranked 69/80 supported requests correctly, but accepted only 13/80 at the conservative refusal threshold. It refused all 20 unsupported requests. That is too little useful coverage for release, and0/20 false acceptance is not a reliability guarantee. No threshold was relaxed after these results. See the [full check](../benchmarks/RUNTIME_OPTIONS_V1.md).

## Run the real local demo

From the repository root:

```sh
uv sync --extra models --locked
uv run python examples/runtime_options_demo.py --device mps
```

The first run may download the pinned public encoder. Add `--offline` once it is cached. Use `--device cpu` on machines without AppleMPS; the recorded timing results are for M4/MPS, not CPU.

Type a request, then `/quit` to exit. Edit [commerce-options.json](../examples/commerce-options.json) and enter `/reload` to change the supplied actions without retraining. The example runs inference locally and displays raw scores and the refusal reason. It is distinct from the public roadmap site's illustrative, non-inference walkthrough.

One-shot CLI:

```sh
uv run yus decide \
  --profile benchmarks/models/runtime-options-v1-profile.json \
  --options examples/commerce-options.json \
  --text 'The lamp arrived broken and will not turn on.' \
  --device mps --offline
```

The committed profile is an experimental commerce development threshold. It is not validated for arbitrary domains, arbitrary option descriptions or production automation.

In the recorded smoke test, this lamp example was correctly ranked as `damage` but the profile abstained: top score 0.5105 was below threshold 0.5703. That is an example of the coverage failure, not a fake successful routing demonstration.

## Python API

```python
from yus import Option, Router

router = Router.from_profile(
    'benchmarks/models/runtime-options-v1-profile.json',
    device='cpu',
)
choices = [
    Option('delivery', 'Find the delivery status of an order already shipped.'),
    Option('damage', 'Help with an item that arrived broken or faulty.'),
    Option('refund', 'Check a refund that was already issued.'),
]
decision = router.decide('The lamp arrived broken and will not turn on.', choices)
print(decision.choice_id)  # An offered ID, or None when the score rule abstains.
print(decision.reason)
print(decision.scores)     # Raw cosine similarities, NOT probabilities.
```

The API also accepts mappings with exactly `id` and `text`. Keep one router loaded for repeated requests. `.prepare(choices)` can precompute option vectors; otherwise `.decide` encodes changed options itself. The bounded cache uses exact description text plus model/revision/preprocessing, never ID alone. Changing a description while reusing an ID correctly recomputes its vector. One router instance serializes inference; no parallel-throughput guarantee is made.

## Result and input contract

`Decision` contains `choice_id`, `reason`, `forced_choice_id`, `scores`, `top_score`, `margin`, `profile_scope` and `score_status`. `.to_dict()` returns JSON-compatible data. `forced_choice_id` is the best-scoring choice even when refused; it is a diagnostic, not an accepted recommendation. Reasons are `selected`, `below_profile_threshold` or `score_tie`.

Supply 2–8 short, distinct English action descriptions with unique nonempty string IDs. IDs are opaque and may change or be reordered. Duplicate normalized descriptions are rejected. Requests above 128 tokens and options above 48 tokens, including model special tokens, are rejected rather than silently truncated. Text must be nonempty and at most 2048 characters; IDs at most 128 characters. Invalid input raises `ValueError`; CLI errors exit nonzero. English is the evaluated scope, not a language detector.

There is no calibrated confidence. Profile thresholds are tied to the encoder revision and preprocessing and require separate development evidence for a new task. The SDK requires a profile rather than quietly inventing a default reliability threshold. Near-tied top scores abstain independently of the threshold.

## Observed resource costs

On this AppleM4/MPS run, 100 decisions with their current options pre-cached had median 5.10 ms and p95 5.69 ms. Option encoding was paid before these timers. Twenty calls with a cleared cache had median 11.77 ms and p95 24.69 ms, including option encoding. Three cached-weight process starts took 2.55–3.48 seconds from launch to exit. These are one shared-host observation, not serving guarantees.

Encoder weights are 90,868,376 serialized bytes; live parameters 90,852,864 bytes. Maximum measured process high-water RSS was 660,307,968 bytes across the main process and three cold children. Separate MPS tensor/driver allocations are overlapping accounting views and are not added to RSS. Python dependencies, runtime and caches are not represented by weight size alone.

Changed-option timing was saved only as aggregates; its 20 raw samples were not retained, so that percentile cannot be independently recomputed. The 100 cached timing samples are retained and were independently checked.

## What this milestone establishes

The real public interface, arbitrary-ID handling, changing choices, bounded cache, explicit refusals and token limits work. All declared permutation/ID/cache/limit fixtures pass, with no request exceptions in the acceptance run. The unchanged frozen encoder is substantially stronger than lexical matching on this authored pack, but falls short of the quality/coverage targets. It is not a general decision-library accuracy claim, a compressed model, a validated abstention policy or a replacement of the banking specialist.

The next quality decision should be driven by this concrete interface and its observed errors, rather than resuming the offline teacher diagnostic chain. This attempt contains no further model or threshold tuning.
