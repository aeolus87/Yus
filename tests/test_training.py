import numpy as np

from yus.train_linear import canonical, probabilities, split_rows


def test_split_removes_test_text_and_keeps_duplicate_training_groups_together():
    train = [{"text": f"message {i}", "category": "a"} for i in range(100)]
    train += [{"text": " MESSAGE  4 ", "category": "a"}]
    test = [{"text": "message 3", "category": "a"}, {"text": "new test", "category": "a"}]
    clean, fit, dev, held = split_rows(train, test, {"banking77-test-0000"})
    assert not {canonical(r["text"]) for r in test} & {canonical(r["text"]) for r in clean}
    assert not {canonical(clean[i]["text"]) for i in fit} & {canonical(clean[i]["text"]) for i in dev}
    assert [i for i, _ in held] == [1]


def test_safe_json_head_roundtrip_and_temperature_preserve_winner():
    import json
    artifact = {"coefficients": [[1., 0.], [0., 1.]], "intercept": [0., 0.], "temperature": 1.}
    x = np.array([[2., 1.], [0., 3.]])
    p = probabilities(x, artifact)
    assert np.allclose(p.sum(axis=1), 1)
    assert np.allclose(p, probabilities(x, json.loads(json.dumps(artifact))))
    artifact["temperature"] = 3.
    assert np.array_equal(p.argmax(axis=1), probabilities(x, artifact).argmax(axis=1))
