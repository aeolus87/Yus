"""Experimental local routing over caller-supplied choices. No actions execute."""
from collections import OrderedDict
from dataclasses import asdict, dataclass
import json
import math
from pathlib import Path
from threading import RLock
from typing import Mapping, Sequence
import unicodedata

from .models import MODELS

MODEL, REVISION = MODELS['cosine']
PREPROCESSING = 'raw-text-v1'
MAX_REQUEST_TOKENS = 128
MAX_OPTION_TOKENS = 48
TIE_TOLERANCE = 1e-7


@dataclass(frozen=True)
class Option:
    id: str
    text: str


@dataclass(frozen=True)
class DecisionProfile:
    threshold: float
    scope: str
    model: str = MODEL
    revision: str = REVISION
    preprocessing: str = PREPROCESSING
    schema_version: int = 1

    def __post_init__(self):
        if (not isinstance(self.threshold, (int, float)) or isinstance(self.threshold, bool)
            or not math.isfinite(self.threshold) or not isinstance(self.scope, str) or not self.scope.strip()
            or (self.model, self.revision, self.preprocessing, self.schema_version) != (MODEL, REVISION, PREPROCESSING, 1)):
            raise ValueError('Invalid profile or incompatible pinned encoder/preprocessing')

    @classmethod
    def load(cls, path):
        data = json.loads(Path(path).read_text())
        return cls(**{k: data[k] for k in ['threshold', 'scope', 'model', 'revision', 'preprocessing', 'schema_version']})


@dataclass(frozen=True)
class Decision:
    choice_id: str | None
    reason: str
    forced_choice_id: str
    scores: dict[str, float]
    top_score: float
    margin: float
    profile_scope: str
    score_status: str = 'Raw cosine similarities, not calibrated confidence or probabilities'

    def to_dict(self):
        return asdict(self)


def _canonical(text):
    return ' '.join(unicodedata.normalize('NFKC', text).casefold().split())


def _text(value, name):
    if not isinstance(value, str) or not value.strip() or len(value) > 2048:
        raise ValueError(f'{name} must be nonempty text with at most 2048 characters')


def normalize_options(options):
    if isinstance(options, (str, bytes)) or not isinstance(options, Sequence) or not 2 <= len(options) <= 8:
        raise ValueError('Supply 2–8 options')
    result = []
    for value in options:
        if isinstance(value, Option): option = value
        elif isinstance(value, Mapping) and set(value) == {'id', 'text'}: option = Option(value['id'], value['text'])
        else: raise ValueError('Each option must be Option(id, text) or a mapping with exactly id/text')
        if not isinstance(option.id, str) or not option.id.strip() or len(option.id) > 128:
            raise ValueError('Option IDs must be nonempty strings, at most 128 characters')
        _text(option.text, 'Option text'); result.append(option)
    if len({o.id for o in result}) != len(result): raise ValueError('Duplicate option IDs')
    if len({_canonical(o.text) for o in result}) != len(result): raise ValueError('Duplicate normalized option text')
    return result


def decide_from_scores(options, scores, profile):
    options = normalize_options(options)
    if len(scores) != len(options) or not all(math.isfinite(float(s)) for s in scores):
        raise ValueError('Nonfinite scores or option/score count mismatch')
    # Text tie order is independent of supplied IDs/order. Ties still abstain.
    ranked = sorted(zip(options, map(float, scores)), key=lambda x: (-x[1], _canonical(x[0].text)))
    top, score = ranked[0]; margin = score-ranked[1][1]
    if margin <= TIE_TOLERANCE: choice, reason = None, 'score_tie'
    elif score < profile.threshold: choice, reason = None, 'below_profile_threshold'
    else: choice, reason = top.id, 'selected'
    return Decision(choice, reason, top.id, {o.id: float(s) for o, s in zip(options, scores, strict=True)},
                    score, margin, profile.scope)


class _MiniLM:
    def __init__(self, device, local_files_only):
        try:
            from sentence_transformers import SentenceTransformer
        except ImportError as exc:
            raise ImportError('Install Yus model dependencies: uv sync --extra models') from exc
        self.model = SentenceTransformer(MODEL, revision=REVISION, device=device,
                                         trust_remote_code=False, local_files_only=local_files_only).float().eval()
        if self.model.max_seq_length < MAX_REQUEST_TOKENS:
            raise ValueError('Pinned encoder token budget differs')

    def validate_tokens(self, text, limit):
        length = len(self.model.tokenizer(text, add_special_tokens=True, truncation=False)['input_ids'])
        if length > limit: raise ValueError(f'Input has {length} tokens; limit is {limit}; truncation is disabled')

    def encode(self, texts):
        return self.model.encode(texts, normalize_embeddings=True, show_progress_bar=False,
                                 batch_size=8, convert_to_numpy=True).tolist()

    def sync(self):
        import torch
        device = str(self.model.device)
        if device.startswith('mps'): torch.mps.synchronize()
        elif device.startswith('cuda'): torch.cuda.synchronize()

    def describe(self):
        return {'model': MODEL, 'revision': REVISION, 'device': str(self.model.device),
                'parameters': sum(p.numel() for p in self.model.parameters()),
                'parameter_bytes': sum(p.numel()*p.element_size() for p in self.model.parameters()),
                'preprocessing': PREPROCESSING, 'max_request_tokens': MAX_REQUEST_TOKENS,
                'max_option_tokens': MAX_OPTION_TOKENS}


class Router:
    """English short-text prototype; caller supplies options on every decision.

    A profile's threshold is scoped to its development task. Abstention is a
    measured score rule, not a guarantee that unsupported requests are detected.
    One instance serializes inference and bounds its text-vector cache.
    """
    def __init__(self, profile: DecisionProfile, *, device='cpu', local_files_only=False,
                 max_cached_options=256, _backend=None):
        if not isinstance(profile, DecisionProfile): raise ValueError('A DecisionProfile is required')
        if not isinstance(max_cached_options, int) or isinstance(max_cached_options, bool) or max_cached_options < 8:
            raise ValueError('Cache capacity must be an integer of at least 8')
        self.profile = profile; self._backend = _backend or _MiniLM(device, local_files_only)
        self._capacity = max_cached_options; self._cache = OrderedDict(); self._lock = RLock()

    @classmethod
    def from_profile(cls, path, **kwargs):
        return cls(DecisionProfile.load(path), **kwargs)

    def _key(self, text):
        return (MODEL, REVISION, PREPROCESSING, text)

    @staticmethod
    def _vectors(value, n):
        if len(value) != n: raise ValueError('Encoder vector count mismatch')
        rows = [tuple(map(float, row)) for row in value]
        if any(len(row) != 384 or not all(math.isfinite(v) for v in row) for row in rows):
            raise ValueError('Invalid encoder vectors')
        return rows

    def _prepare(self, options):
        for o in options: self._backend.validate_tokens(o.text, MAX_OPTION_TOKENS)
        # Protect requested hits before new entries can evict old LRU vectors.
        for o in options:
            if self._key(o.text) in self._cache: self._cache.move_to_end(self._key(o.text))
        missing = [o.text for o in options if self._key(o.text) not in self._cache]
        if missing:
            vectors = self._vectors(self._backend.encode(missing), len(missing))
            for text, vector in zip(missing, vectors, strict=True):
                self._cache[self._key(text)] = vector
                if len(self._cache) > self._capacity: self._cache.popitem(last=False)
        for o in options: self._cache.move_to_end(self._key(o.text))

    def prepare(self, options):
        """Cache option TEXT vectors; this cost is separate from cached timing."""
        with self._lock: self._prepare(normalize_options(options))

    def decide(self, request, options):
        _text(request, 'Request'); opts = normalize_options(options)
        with self._lock:
            self._backend.validate_tokens(request, MAX_REQUEST_TOKENS)
            self._prepare(opts)
            query = self._vectors(self._backend.encode([request]), 1)[0]
            scores = [math.fsum(a*b for a, b in zip(query, self._cache[self._key(o.text)], strict=True)) for o in opts]
            return decide_from_scores(opts, scores, self.profile)

    def clear_cache(self):
        with self._lock: self._cache.clear()

    def sync(self):
        self._backend.sync()

    def describe(self):
        return {**self._backend.describe(), 'cache_capacity': self._capacity,
                'cached_option_texts': len(self._cache), 'profile': asdict(self.profile),
                'scope_note': 'Experimental routing only; no tools/actions execute; no calibrated confidence'}
