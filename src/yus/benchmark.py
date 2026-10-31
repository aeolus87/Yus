"""Dataset identity, deterministic sharding and strict evaluation accounting."""
from __future__ import annotations

import hashlib
import json
import math
import statistics
from pathlib import Path


def digest(value) -> str:
    return hashlib.sha256(json.dumps(value, sort_keys=True, ensure_ascii=False, allow_nan=False).encode()).hexdigest()


def read_dataset(path: str | Path) -> tuple[dict, str]:
    data = json.loads(Path(path).read_text())
    cases = data["cases"]
    if not cases or len({c["id"] for c in cases}) != len(cases):
        raise ValueError("Dataset must contain nonempty, unique case IDs")
    for c in cases:
        keys = [o["id"] for o in c["options"]]
        if len(keys) < 2 or len(set(keys)) != len(keys) or c["gold"] not in keys:
            raise ValueError(f"Invalid candidates/gold in {c['id']}")
        if not isinstance(c["state"], str) or not isinstance(c["instruction"], str):
            raise ValueError("State and instruction must be strings")
    return data, digest(data)


def assigned(case_id: str, index: int, count: int) -> bool:
    if count < 1 or not 0 <= index < count:
        raise ValueError("Require 0 <= shard-index < shard-count")
    return int(hashlib.sha256(case_id.encode()).hexdigest(), 16) % count == index


def write_new(path: str | Path, value) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("x") as f:
        json.dump(value, f, indent=2, ensure_ascii=False, allow_nan=False)
        f.write("\n")


def percentile(values: list[float], q: float) -> float | None:
    if not values:
        return None
    ordered = sorted(values)
    position = (len(ordered) - 1) * q
    lo, hi = math.floor(position), math.ceil(position)
    return ordered[lo] + (ordered[hi] - ordered[lo]) * (position - lo)


def score(cases: list[dict], predictions: list[dict]) -> dict:
    known = {c["id"]: c for c in cases}
    by_id = {}
    for p in predictions:
        if p["id"] not in known or p["id"] in by_id:
            raise ValueError("Unknown or duplicate prediction ID")
        by_id[p["id"]] = p
    correct = failed = missing = 0
    nll = brier = 0.0
    calibration = []
    for c in cases:
        p = by_id.get(c["id"])
        options = {o["id"] for o in c["options"]}
        if p is None:
            missing += 1
        probs = p.get("probabilities") if p and not p.get("error") else None
        if probs is not None:
            if set(probs) != options or not all(isinstance(v, (int, float)) and math.isfinite(v) and 0 <= v <= 1 for v in probs.values()):
                raise ValueError("Invalid probability payload")
            if not math.isclose(sum(probs.values()), 1, abs_tol=1e-5):
                raise ValueError("Probabilities must sum to one")
            if p.get("choice") not in options or probs[p["choice"]] != max(probs.values()):
                raise ValueError("Choice must be a probability maximizer")
            hit = p["choice"] == c["gold"]
            correct += int(hit)
            calibration.append((max(probs.values()), int(hit)))
        else:
            # Errors are explicitly wrong, even when the first option is gold.
            failed += 1
            probs = {k: 1 / len(options) for k in options}
        nll -= math.log(max(probs[c["gold"]], 1e-12))
        brier += sum((v - int(k == c["gold"])) ** 2 for k, v in probs.items())
    n = len(cases)
    bins = []
    for i in range(10):
        bucket = [(p, y) for p, y in calibration if min(int(p * 10), 9) == i]
        if bucket:
            bins.append(len(bucket) / len(calibration) * abs(statistics.mean(p for p, _ in bucket) - statistics.mean(y for _, y in bucket)))
    return {"n": n, "correct": correct, "accuracy": correct / n, "failed_or_missing": failed,
            "missing": missing, "nll_all_uniform_failure_penalty": nll / n,
            "brier_all_uniform_failure_penalty": brier / n,
            "ece_10bin_successful_only": sum(bins) if calibration else None,
            "calibration_n": len(calibration), "probability_status": "Uncalibrated normalized preferences; not validated confidence"}


def merge(data: dict, dataset_hash: str, runs: list[dict]) -> dict:
    if not runs:
        raise ValueError("No runs supplied")
    first = runs[0]
    config = first["config"]
    count = first["shard"]["count"]
    indexes = set()
    predictions = []
    timings = []
    for run in runs:
        if run["dataset_sha256"] != dataset_hash or run["config"] != config or run["implementation_sha256"] != first["implementation_sha256"]:
            raise ValueError("Dataset, implementation or experiment config mismatch")
        shard = run["shard"]
        if shard["count"] != count or shard["index"] in indexes:
            raise ValueError("Duplicate shard or different shard count")
        indexes.add(shard["index"])
        expected = {c["id"] for c in data["cases"] if assigned(c["id"], shard["index"], count)}
        actual = [p["id"] for p in run["predictions"]]
        if len(set(actual)) != len(actual) or set(actual) != expected:
            raise ValueError("Shard is incomplete, duplicated or contains foreign cases")
        predictions.extend(run["predictions"])
        elapsed = [p["latency_ms"] for p in run["predictions"] if not p.get("error")]
        timings.append({"worker": run["worker"], "shard": shard, "successful_n": len(elapsed),
                        "median_ms": percentile(elapsed, .5), "p95_ms": percentile(elapsed, .95),
                        "setup_seconds": run["setup_seconds"], "model_info": run.get("model_info")})
    if indexes != set(range(count)):
        raise ValueError("Missing shard files")
    return {"dataset_sha256": dataset_hash, "config": config, "implementation_sha256": first["implementation_sha256"],
            "metrics": score(data["cases"], predictions), "worker_timings": timings,
            "timing_note": "Timings are kept per worker, never pooled across machines. Warmed request latency excludes model load and candidate-cache setup, reported separately.",
            "predictions": sorted(predictions, key=lambda p: p["id"])}
