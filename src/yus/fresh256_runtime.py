"""Isolated research router. Public Router and existing profiles remain unchanged."""
from collections import OrderedDict
from dataclasses import dataclass, asdict
import json
import math
import re
from threading import RLock

from .runtime import MODEL, REVISION, _MiniLM, Router, normalize_options, _text, decide_from_scores

INTERFACE = 'whole-prose-256-v1'


@dataclass(frozen=True)
class FreshProfile:
    threshold: float
    protocol_sha256: str
    calibration_sha256: str
    interface: str = INTERFACE
    model: str = MODEL
    revision: str = REVISION
    request_limit: int = 128
    option_limit: int = 256
    character_limit: int = 2048
    schema_version: int = 2

    def __post_init__(self):
        if (type(self.threshold) not in (int, float) or not math.isfinite(self.threshold) or
            any(not isinstance(v, str) or not re.fullmatch('[a-f0-9]{64}', v) for v in (self.protocol_sha256, self.calibration_sha256)) or
            (self.interface, self.model, self.revision, self.request_limit, self.option_limit, self.character_limit, self.schema_version) !=
            (INTERFACE, MODEL, REVISION, 128, 256, 2048, 2)):
            raise ValueError('Incompatible fresh research profile')

    @property
    def scope(self):
        return 'Exploratory fresh long-only pilot; provisional AI-reviewed targets; no runtime promotion'


class FreshRouter:
    def __init__(self, protocol_sha256, profile=None, *, device='mps', option_limit=256, capacity=256, _backend=None):
        if not isinstance(protocol_sha256, str) or not re.fullmatch('[a-f0-9]{64}', protocol_sha256):
            raise ValueError('Exact protocol binding required')
        if profile is not None and (not isinstance(profile, FreshProfile) or profile.protocol_sha256 != protocol_sha256 or option_limit != 256):
            raise ValueError('Old or mismatched profile cannot be reused')
        if type(option_limit) is not int or option_limit not in (48, 256) or type(capacity) is not int or capacity < 8:
            raise ValueError('Unsupported research limits')
        self.protocol_sha256 = protocol_sha256; self.profile = profile; self.option_limit = option_limit
        self.backend = _backend or _MiniLM(device, True)
        if _backend is None and self.backend.model.max_seq_length != 256:
            raise ValueError('Native frozen wrapper must remain256')
        self.capacity = capacity; self.cache = OrderedDict(); self.lock = RLock()
        self.hits = self.misses = 0

    def _key(self, text):
        return (MODEL, REVISION, INTERFACE, self.option_limit, 128, 2048, text)

    def _prepare(self, options):
        for o in options: self.backend.validate_tokens(o.text, self.option_limit)
        for o in options:
            if self._key(o.text) in self.cache: self.cache.move_to_end(self._key(o.text)); self.hits += 1
        missing = [o.text for o in options if self._key(o.text) not in self.cache]
        if missing:
            vectors = Router._vectors(self.backend.encode(missing), len(missing)); self.misses += len(missing)
            for text, vector in zip(missing, vectors, strict=True):
                self.cache[self._key(text)] = vector
                if len(self.cache) > self.capacity: self.cache.popitem(last=False)
        for o in options: self.cache.move_to_end(self._key(o.text))

    def prepare(self, options):
        with self.lock: self._prepare(normalize_options(options))

    def score(self, request, options):
        _text(request, 'Request'); options = normalize_options(options)
        with self.lock:
            self.backend.validate_tokens(request, 128); self._prepare(options)
            query = Router._vectors(self.backend.encode([request]), 1)[0]
            return {o.id: math.fsum(a*b for a,b in zip(query, self.cache[self._key(o.text)], strict=True)) for o in options}

    def decide(self, request, options):
        if self.profile is None: raise ValueError('Fresh calibrated profile required for acceptance')
        options = normalize_options(options); scores = self.score(request, options)
        return decide_from_scores(options, [scores[o.id] for o in options], self.profile)

    def decide_json(self, request, options):
        return json.dumps(self.decide(request, options).to_dict(), allow_nan=False, separators=(',', ':'))

    def clear_cache(self):
        with self.lock: self.cache.clear()

    def sync(self): self.backend.sync()

    def describe(self):
        return {**self.backend.describe(), 'research_interface': INTERFACE, 'preprocessing': INTERFACE,
                'embedding_preprocessing': 'raw-text-v1', 'max_option_tokens': self.option_limit, 'option_limit': self.option_limit,
                'request_limit': 128, 'character_limit': 2048, 'capacity': self.capacity,
                'cache_entries': len(self.cache), 'cache_hits': self.hits, 'cache_misses': self.misses,
                'profile': asdict(self.profile) if self.profile else None}
