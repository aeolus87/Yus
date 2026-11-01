from __future__ import annotations

import argparse
import csv
import hashlib
import importlib.metadata
import io
import json
import platform
import random
import socket
import time
import urllib.request
from pathlib import Path

from .benchmark import assigned, digest, merge, read_dataset, write_new
from .models import MODELS

DATA_REVISION = "57ec275d8078af65b7731c2a98be812d844a6d6b"


def prepare(args):
    base = f"https://raw.githubusercontent.com/PolyAI-LDN/task-specific-datasets/{DATA_REVISION}/banking_data/"
    raw = {f: urllib.request.urlopen(base + f, timeout=60).read() for f in ["test.csv", "categories.json"]}
    categories = json.loads(raw["categories.json"])
    rows = list(csv.DictReader(io.StringIO(raw["test.csv"].decode())))
    if args.limit < 1 or args.limit > len(rows):
        raise ValueError(f"Limit must be 1..{len(rows)}")
    indexes = sorted(random.Random(args.seed).sample(range(len(rows)), args.limit))
    options = [{"id": c, "text": c.replace("_", " ")} for c in categories]
    cases = [{"id": f"banking77-test-{i:04d}", "state": rows[i]["text"],
              "instruction": "Choose the banking support intent that best describes this customer request.",
              "options": options, "gold": rows[i]["category"]} for i in indexes]
    data = {"schema_version": 1, "dataset": "BANKING77", "split": "test", "seed": args.seed,
            "source": base, "source_sha256": {k: hashlib.sha256(v).hexdigest() for k, v in raw.items()},
            "license": "CC BY 4.0 (upstream dataset); retain attribution", "cases": cases,
            "note": "Deterministic test sample; all 77 candidates retained. No training or threshold fitting on these cases."}
    write_new(args.output, data)
    print(json.dumps({"cases": len(cases), "dataset_sha256": digest(data), "output": args.output}))


def implementation_hash():
    return digest({p.name: hashlib.sha256(p.read_bytes()).hexdigest() for p in sorted(Path(__file__).parent.glob("*.py"))})


def classify(args):
    import numpy as np
    from sentence_transformers import SentenceTransformer
    from .train_linear import probabilities
    artifact = json.loads(Path(args.model).read_text())
    if (artifact["encoder"], artifact["revision"]) != MODELS["cosine"]:
        raise ValueError("This classifier supports the pinned MiniLM encoder only")
    classes = artifact["classes"]
    coefficients = np.asarray(artifact["coefficients"])
    intercept = np.asarray(artifact["intercept"])
    if (not args.text.strip() or len(classes) != len(set(classes)) or
            coefficients.shape != (len(classes), 384) or intercept.shape != (len(classes),) or
            not np.isfinite(coefficients).all() or not np.isfinite(intercept).all() or
            not np.isfinite(artifact["temperature"]) or artifact["temperature"] <= 0):
        raise ValueError("Empty text or invalid classifier artifact")
    model = SentenceTransformer(artifact["encoder"], revision=artifact["revision"], device=args.device,
                                trust_remote_code=False).float().eval()
    features = model.encode([artifact["query_instruction"] + "\n" + args.text], normalize_embeddings=True)
    p = probabilities(features, artifact)[0]
    order = p.argsort()[::-1][:5]
    print(json.dumps({"choice": classes[int(order[0])], "top_5": [{"intent": classes[int(i)], "probability": float(p[i])} for i in order],
                      "scope": artifact["scope"], "warning": "No unknown-intent rejection; probabilities are not a reliability guarantee."}, indent=2))


def decide(args):
    from .runtime import Router, normalize_options
    try:
        options = normalize_options(json.loads(Path(args.options).read_text()))
        router = Router.from_profile(args.profile, device=args.device, local_files_only=args.offline)
        print(json.dumps(router.decide(args.text, options).to_dict(), indent=2))
    except (ValueError, OSError) as exc:
        raise SystemExit(f'Invalid routing input or profile: {exc}') from exc


def run(args):
    from .models import Baseline
    data, identity = read_dataset(args.dataset)
    if Path(args.output).exists():
        raise FileExistsError(args.output)
    cases = [c for c in data["cases"] if assigned(c["id"], args.shard_index, args.shard_count)]
    if not cases:
        raise ValueError("Empty shard; reduce shard count")
    start = time.perf_counter()
    model = Baseline(args.backend, args.device, args.batch_size)
    model.prime(cases)
    model.predict(cases[0], args.variant)
    model.sync()
    setup = time.perf_counter() - start
    model_info = model.describe(cases, args.variant)
    predictions = []
    for i, case in enumerate(cases):
        model.sync()
        t0 = time.perf_counter()
        try:
            result = model.predict(case, args.variant)
            model.sync()
        except Exception as exc:
            result = {"error": type(exc).__name__ + ": " + str(exc)[:300]}
        result.update(id=case["id"], latency_ms=(time.perf_counter() - t0) * 1000)
        predictions.append(result)
        if (i + 1) % 25 == 0:
            print(f"{i + 1}/{len(cases)}", flush=True)
    packages = {name: importlib.metadata.version(name) for name in ["torch", "transformers", "sentence-transformers"]}
    record = {"schema_version": 1, "dataset_sha256": identity, "implementation_sha256": implementation_hash(),
              "config": {"backend": args.backend, "model": MODELS[args.backend][0], "revision": MODELS[args.backend][1],
                         "variant": args.variant, "batch_size": args.batch_size, "dtype": "float32",
                         "packages": {k: v.split('+')[0] for k, v in packages.items()}},
              "worker": {"label": args.worker or socket.gethostname(), "os": platform.platform(), "machine": platform.machine(),
                         "device": args.device, "python": platform.python_version(), "package_builds": packages},
              "model_info": model_info,
              "shard": {"index": args.shard_index, "count": args.shard_count}, "setup_seconds": setup, "predictions": predictions}
    write_new(args.output, record)
    print(json.dumps({"output": args.output, "cases": len(cases), "errors": sum("error" in p for p in predictions)}))


def main():
    parser = argparse.ArgumentParser(description="Yus reproducible baseline and multi-machine benchmark runner")
    sub = parser.add_subparsers(dest="command", required=True)
    p = sub.add_parser('decide', help='Experimental local routing over 2–8 caller-supplied choices')
    p.add_argument('--profile', required=True)
    p.add_argument('--options', required=True, help='JSON file containing [{"id": ..., "text": ...}, ...]')
    p.add_argument('--text', required=True)
    p.add_argument('--device', choices=['cpu', 'mps', 'cuda'], default='cpu')
    p.add_argument('--offline', action='store_true', help='Use cached model files only')
    p.set_defaults(func=decide)
    p = sub.add_parser("classify", help="Use the task-specific trained banking head")
    p.add_argument("--model", required=True)
    p.add_argument("--text", required=True)
    p.add_argument("--device", choices=["cpu", "mps", "cuda"], default="cpu")
    p.set_defaults(func=classify)
    p = sub.add_parser("prepare-banking77")
    p.add_argument("--limit", type=int, default=200)
    p.add_argument("--seed", type=int, default=87)
    p.add_argument("--output", required=True)
    p.set_defaults(func=prepare)
    p = sub.add_parser("run")
    p.add_argument("--dataset", required=True)
    p.add_argument("--backend", choices=MODELS, default="cosine")
    p.add_argument("--variant", choices=["native", "repeat"], default="native")
    p.add_argument("--device", choices=["cpu", "mps", "cuda"], default="cpu")
    p.add_argument("--batch-size", type=int, default=32)
    p.add_argument("--shard-index", type=int, default=0)
    p.add_argument("--shard-count", type=int, default=1)
    p.add_argument("--worker")
    p.add_argument("--output", required=True)
    p.set_defaults(func=run)
    p = sub.add_parser("merge")
    p.add_argument("--dataset", required=True)
    p.add_argument("--runs", nargs="+", required=True)
    p.add_argument("--output", required=True)
    def merge_command(a):
        data, identity = read_dataset(a.dataset)
        result = merge(data, identity, [json.loads(Path(p).read_text()) for p in a.runs])
        write_new(a.output, result)
        print(json.dumps(result["metrics"]))
    p.set_defaults(func=merge_command)
    args = parser.parse_args()
    if getattr(args, "batch_size", 1) < 1:
        parser.error("batch-size must be positive")
    args.func(args)


if __name__ == "__main__":
    main()
