"""Train a small task-specific head; never a claim of general typed decisions."""
from __future__ import annotations

import argparse
import csv
import hashlib
import io
import json
import platform
import re
import time
import urllib.request
from pathlib import Path

from .benchmark import digest, percentile, write_new
from .cli import DATA_REVISION, implementation_hash
from .models import MODELS

INSTRUCTION = "Choose the banking support intent that best describes this customer request."


def canonical(text):
    return re.sub(r"\s+", " ", text).strip().casefold()


def split_rows(train, test, exploratory_ids):
    from sklearn.model_selection import GroupShuffleSplit
    test_texts = {canonical(r["text"]) for r in test}
    clean = [r for r in train if canonical(r["text"]) not in test_texts]
    groups = [canonical(r["text"]) for r in clean]
    fit, dev = next(GroupShuffleSplit(test_size=.1, random_state=87).split(clean, groups=groups))
    held = [(i, r) for i, r in enumerate(test) if f"banking77-test-{i:04d}" not in exploratory_ids]
    return clean, fit, dev, held


def probabilities(features, artifact):
    import numpy as np
    logits = (features @ np.asarray(artifact["coefficients"]).T + np.asarray(artifact["intercept"])) / artifact["temperature"]
    logits -= logits.max(axis=-1, keepdims=True)
    p = np.exp(logits)
    return p / p.sum(axis=-1, keepdims=True)


def main():
    import numpy as np
    import torch
    from scipy.optimize import minimize_scalar
    from sentence_transformers import SentenceTransformer
    from sklearn.linear_model import LogisticRegression
    from threadpoolctl import threadpool_limits
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--exploratory-dataset", required=True)
    parser.add_argument("--device", choices=["cpu", "mps", "cuda"], default="cpu")
    parser.add_argument("--output", required=True)
    parser.add_argument("--report", required=True)
    a = parser.parse_args()
    if Path(a.output).exists() or Path(a.report).exists():
        raise FileExistsError("Refusing to overwrite model or report")
    source = f"https://raw.githubusercontent.com/PolyAI-LDN/task-specific-datasets/{DATA_REVISION}/banking_data/"
    raw = {n: urllib.request.urlopen(source + n, timeout=60).read() for n in ["train.csv", "test.csv"]}
    train, test = [list(csv.DictReader(io.StringIO(raw[n].decode()))) for n in ["train.csv", "test.csv"]]
    exploration = json.loads(Path(a.exploratory_dataset).read_text())
    if exploration["source_sha256"]["test.csv"] != hashlib.sha256(raw["test.csv"]).hexdigest():
        raise ValueError("Exploratory and final test source revisions differ")
    excluded = {r["id"] for r in exploration["cases"]}
    if not excluded <= {f"banking77-test-{i:04d}" for i in range(len(test))}:
        raise ValueError("Invalid exploratory case IDs")
    clean, fit, dev, held = split_rows(train, test, excluded)
    model_id, revision = MODELS["cosine"]
    model = SentenceTransformer(model_id, revision=revision, device=a.device, trust_remote_code=False).float().eval()
    print(f"Encoding {len(clean)} training-source rows; final test remains excluded from fitting", flush=True)
    t0 = time.perf_counter()
    features = model.encode([INSTRUCTION + "\n" + r["text"] for r in clean], batch_size=64,
                            normalize_embeddings=True, show_progress_bar=True)
    labels = np.array([r["category"] for r in clean])
    if set(labels[fit]) != set(labels):
        raise ValueError("Training split lacks a class")
    trials = []
    best = None
    with threadpool_limits(limits=4):
        for c in [.1, 1, 10, 100]:
            classifier = LogisticRegression(C=c, max_iter=1000)
            classifier.fit(features[fit], labels[fit])
            accuracy = float(np.mean(classifier.predict(features[dev]) == labels[dev]))
            trials.append({"C": c, "dev_accuracy": accuracy, "iterations": classifier.n_iter_.tolist()})
            print(json.dumps(trials[-1]), flush=True)
            if best is None or accuracy > best[0]:
                best = accuracy, c, classifier
    _, c, classifier = best
    dev_logits = classifier.decision_function(features[dev])
    class_to_index = {k: i for i, k in enumerate(classifier.classes_)}
    dev_gold = np.array([class_to_index[y] for y in labels[dev]])
    def nll(temp):
        from scipy.special import logsumexp
        z = dev_logits / temp
        return float(np.mean(logsumexp(z, axis=1) - z[np.arange(len(z)), dev_gold]))
    fit_temp = minimize_scalar(nll, bounds=(.5, 5), method="bounded")
    if not fit_temp.success:
        raise RuntimeError("Temperature fit failed")
    artifact = {"schema_version": 1, "scope": "BANKING77 fixed 77-intent classifier; not arbitrary-choice or unseen-task decision model",
                "encoder": model_id, "revision": revision, "normalized_embeddings": True, "query_instruction": INSTRUCTION,
                "classes": classifier.classes_.tolist(), "coefficients": classifier.coef_.tolist(),
                "intercept": classifier.intercept_.tolist(), "temperature": float(fit_temp.x), "selected_C": c,
                "source": source, "training_source_sha256": hashlib.sha256(raw["train.csv"]).hexdigest(),
                "fit_row_indices_after_dedup": fit.tolist(), "dev_row_indices_after_dedup": dev.tolist(),
                "encoder_frozen": True}
    training_seconds = time.perf_counter() - t0
    # Freeze all learned parameters and settings before the final evaluation.
    write_new(a.output, artifact)
    print(f"Model frozen. Evaluating {len(held)} previously excluded test requests", flush=True)
    final_features = model.encode([INSTRUCTION + "\n" + r["text"] for _, r in held], batch_size=64,
                                  normalize_embeddings=True, show_progress_bar=True)
    p = probabilities(final_features, artifact)
    pred = p.argmax(axis=1)
    gold = np.array([class_to_index[r["category"]] for _, r in held])
    correct = int(np.sum(pred == gold))
    # Matched frozen-embedding baseline on the same previously uninspected cases.
    candidate_vectors = model.encode([k.replace("_", " ") for k in artifact["classes"]], normalize_embeddings=True)
    cosine_pred = (final_features @ candidate_vectors.T).argmax(axis=1)
    predictions = [{"id": f"banking77-test-{i:04d}", "gold": r["category"], "choice": artifact["classes"][int(j)],
                    "top_probability": float(v.max()), "cosine_choice": artifact["classes"][int(b)]}
                   for (i, r), j, v, b in zip(held, pred, p, cosine_pred)]
    def sync():
        if a.device == "mps":
            torch.mps.synchronize()
        elif a.device == "cuda":
            torch.cuda.synchronize()
    # Separate warmed batch-one timings; accuracy above uses efficient batches.
    elapsed = []
    model.encode(INSTRUCTION + "\n" + held[0][1]["text"], normalize_embeddings=True)
    sync()
    for _, row in held[:200]:
        sync(); started = time.perf_counter()
        vector = model.encode(INSTRUCTION + "\n" + row["text"], normalize_embeddings=True)
        probabilities(vector[None, :], artifact).argmax(axis=1)
        sync(); elapsed.append((time.perf_counter() - started) * 1000)
    result = {"scope": artifact["scope"], "source": source, "implementation_sha256": implementation_hash(),
              "source_sha256": {k: hashlib.sha256(v).hexdigest() for k, v in raw.items()},
              "exploratory_dataset_sha256": digest(exploration), "excluded_exploratory_cases": len(excluded),
              "exact_train_test_overlaps_removed": len(train) - len(clean), "fit_n": len(fit), "dev_n": len(dev),
              "test_n": len(held), "test_correct": correct, "test_accuracy": correct / len(held),
              "cosine_test_correct": int(np.sum(cosine_pred == gold)),
              "cosine_test_accuracy": float(np.mean(cosine_pred == gold)),
              "trials": trials, "model_sha256": digest(artifact), "selected_C": c,
              "temperature": artifact["temperature"], "training_seconds_excluding_model_load": training_seconds,
              "encoder_parameters": sum(p.numel() for p in model.parameters()),
              "head_parameters": int(classifier.coef_.size + classifier.intercept_.size),
              "timing": {"n": len(elapsed), "batch_size": 1, "median_ms": percentile(elapsed, .5), "p95_ms": percentile(elapsed, .95),
                         "note": "Warmed instruction/state tokenization + frozen encoder + learned head; model load excluded."},
              "device": a.device, "platform": platform.platform(), "predictions": predictions,
              "limitations": ["Task-specific fixed labels; does not establish unseen-task or arbitrary-option performance.",
                              "Temperature was fitted on development data; transfer calibration is not guaranteed.",
                              "Public pretrained encoder training exposure is unknown; dedup removes exact canonical text matches only.",
                              "Test sample excludes all 200 previously inspected cases; no final-test hyperparameter selection."]}
    write_new(a.report, result)
    print(json.dumps({k: v for k, v in result.items() if k not in ["predictions", "trials"]}, indent=2))


if __name__ == "__main__":
    main()
