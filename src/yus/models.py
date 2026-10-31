"""Existing pretrained baselines, not a newly trained Yus model."""
from __future__ import annotations

import math

MODELS = {
    "cosine": ("sentence-transformers/all-MiniLM-L6-v2", "1110a243fdf4706b3f48f1d95db1a4f5529b4d41"),
    "cross": ("cross-encoder/ms-marco-MiniLM-L6-v2", "233902d25c440f23af6f7d6e94d2946bac0bee0a"),
}


class Baseline:
    def __init__(self, backend: str, device: str, batch_size: int):
        import torch
        from sentence_transformers import CrossEncoder, SentenceTransformer
        self.backend, self.batch_size = backend, batch_size
        model, revision = MODELS[backend]
        self.cache = {}
        if backend == "cosine":
            self.model = SentenceTransformer(model, revision=revision, device=device, trust_remote_code=False)
        else:
            self.model = CrossEncoder(model, revision=revision, device=device, trust_remote_code=False,
                                      activation_fn=torch.nn.Identity(), max_length=512)
        self.model.model.float() if backend == "cross" else self.model.float()
        self.model.eval()

    def describe(self, cases, variant):
        limit = self.model.max_seq_length if self.backend == "cosine" else 512
        tokenizer = self.model.tokenizer
        over_limit = 0
        max_tokens = 0
        for case in cases:
            query = case["instruction"] + "\n" + case["state"]
            if variant == "repeat":
                query = query + "\nRead the same input again:\n" + query
            if self.backend == "cosine":
                lengths = [len(tokenizer(query)["input_ids"])]
                lengths += [len(tokenizer(o["text"])["input_ids"]) for o in case["options"]]
            else:
                lengths = [len(tokenizer(query, o["text"])["input_ids"]) for o in case["options"]]
            max_tokens = max(max_tokens, max(lengths))
            over_limit += int(max(lengths) > limit)
        base = self.model.model if self.backend == "cross" else self.model
        return {"parameters": sum(p.numel() for p in base.parameters()),
                "parameter_bytes": sum(p.numel() * p.element_size() for p in base.parameters()),
                "max_sequence_length": limit, "max_observed_input_tokens": max_tokens,
                "requests_with_truncation": over_limit,
                "memory_note": "Parameter bytes exclude activations, cache, runtime, tokenizer and allocator overhead; peak memory not measured."}

    def sync(self):
        import torch
        if str(self.model.device).startswith("mps"):
            torch.mps.synchronize()
        elif str(self.model.device).startswith("cuda"):
            torch.cuda.synchronize()

    def prime(self, cases):
        if self.backend != "cosine":
            return
        texts = sorted({o["text"] for c in cases for o in c["options"]})
        vectors = self.model.encode(texts, batch_size=self.batch_size, normalize_embeddings=True, show_progress_bar=False)
        self.cache.update(zip(texts, vectors))

    def predict(self, case: dict, variant: str) -> dict:
        import torch
        query = case["instruction"] + "\n" + case["state"]
        if variant == "repeat":
            query = query + "\nRead the same input again:\n" + query
        texts = [o["text"] for o in case["options"]]
        if self.backend == "cosine":
            vector = self.model.encode(query, normalize_embeddings=True, show_progress_bar=False)
            scores = [float(vector @ self.cache[t]) for t in texts]
        else:
            scores = self.model.predict([(query, t) for t in texts], batch_size=self.batch_size,
                                        activation_fn=torch.nn.Identity(), show_progress_bar=False).tolist()
        if len(scores) != len(texts) or not all(math.isfinite(s) for s in scores):
            raise ValueError("Invalid model scores")
        top = max(scores)
        exp = [math.exp(s - top) for s in scores]
        probs = [v / sum(exp) for v in exp]
        keys = [o["id"] for o in case["options"]]
        return {"choice": keys[scores.index(top)], "probabilities": dict(zip(keys, probs)), "scores": dict(zip(keys, scores))}
