import copy

import pytest

from yus.benchmark import assigned, digest, merge, score, write_new


def cases():
    return [{"id": f"case-{i}", "state": "text", "instruction": "choose", "gold": "a",
             "options": [{"id": "a", "text": "A"}, {"id": "b", "text": "B"}]} for i in range(30)]


def prediction(c):
    return {"id": c["id"], "choice": "a", "probabilities": {"a": .8, "b": .2}, "latency_ms": 1.0}


def runs():
    data = {"cases": cases()}
    return data, [{"dataset_sha256": digest(data), "implementation_sha256": "same-code",
                   "config": {"model": "same-model", "revision": "frozen"},
                   "shard": {"index": i, "count": 3}, "worker": {"label": f"worker-{i}"},
                   "setup_seconds": 2,
                   "predictions": [prediction(c) for c in data["cases"] if assigned(c["id"], i, 3)]} for i in range(3)]


def test_failure_never_gets_first_option_credit():
    c = cases()[:1]
    report = score(c, [{"id": c[0]["id"], "error": "timeout"}])
    assert report["correct"] == 0
    assert report["failed_or_missing"] == 1
    assert report["brier_all_uniform_failure_penalty"] == .5


def test_missing_decisions_stay_in_denominator():
    report = score(cases(), [prediction(cases()[0])])
    assert report["accuracy"] == 1 / 30
    assert report["missing"] == 29


def test_shards_partition_without_overlap():
    for c in cases():
        assert sum(assigned(c["id"], i, 3) for i in range(3)) == 1
    with pytest.raises(ValueError):
        assigned("x", 3, 3)


def test_multi_worker_merge_equals_complete_evaluation():
    data, files = runs()
    merged = merge(data, digest(data), files)
    assert merged["metrics"] == score(data["cases"], [prediction(c) for c in data["cases"]])
    assert len(merged["worker_timings"]) == 3
    assert len(merged["predictions"]) == 30


@pytest.mark.parametrize("damage", ["missing-shard", "duplicate-shard", "missing-case", "foreign-case", "duplicate-case", "config", "dataset", "implementation"])
def test_merge_rejects_broken_distributed_runs(damage):
    data, files = runs()
    if damage == "missing-shard":
        files.pop()
    elif damage == "duplicate-shard":
        files.append(copy.deepcopy(files[0]))
    elif damage == "missing-case":
        files[0]["predictions"].pop()
    elif damage == "foreign-case":
        files[0]["predictions"][0]["id"] = "unknown"
    elif damage == "duplicate-case":
        files[0]["predictions"].append(copy.deepcopy(files[0]["predictions"][0]))
    elif damage == "config":
        files[0]["config"]["revision"] = "different"
    elif damage == "dataset":
        files[0]["dataset_sha256"] = "different"
    else:
        files[0]["implementation_sha256"] = "different"
    with pytest.raises(ValueError):
        merge(data, digest(data), files)


@pytest.mark.parametrize("probabilities", [{"a": float("nan"), "b": .2}, {"a": -.1, "b": 1.1}, {"a": .2, "b": .2}, {"a": .8, "wrong": .2}])
def test_bad_distributions_cannot_enter_metrics(probabilities):
    p = prediction(cases()[0])
    p["probabilities"] = probabilities
    with pytest.raises(ValueError):
        score(cases()[:1], [p])


def test_artifacts_are_not_silently_overwritten(tmp_path):
    path = tmp_path / "run.json"
    write_new(path, {"result": 1})
    with pytest.raises(FileExistsError):
        write_new(path, {"result": 2})
