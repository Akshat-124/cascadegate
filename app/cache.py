"""Semantic cache with safety exclusions (#13).

Cache hits are the cheapest tokens; wrong cache hits are the most
expensive mistakes. Design choices, in order of importance:

1. **Safety first.** Risk-flagged requests (policy
   ``cache.no_cache_risk_flags``) and personalized/time-sensitive
   requests are never cached and never served from cache.
2. **Tenant isolation.** Entries are stored and looked up per tenant;
   one tenant's answers can never serve another tenant.
3. **Verified answers only.** The gateway stores an answer only after
   deterministic verification passes, so a bad cheap answer cannot
   poison the cache.
4. **No raw prompts stored.** Entries keep the embedding, the answer,
   and metadata — not the prompt text.
5. **Threshold from a sweep, not a guess.** The similarity threshold
   in policy.yaml was chosen by `evals/cache_sweep.py` on golden
   dataset prompts (see evals/results/cache-threshold-sweep.md).

Embeddings are local and deterministic: a signed hashing embedding
over word unigrams+bigrams, L2-normalised, cosine similarity. No
external embedding API, no per-call cost, works offline in CI. It is
weaker than a neural embedding model — the high threshold from the
sweep reflects that — and the store/embedding seam is where a neural
embedder would slot in.

Storage: in-memory by default; Redis when CACHE_BACKEND=redis
(docker-compose sets this). Redis failures degrade to cache misses,
never to user-facing errors.
"""

from __future__ import annotations

import hashlib
import json
import math
import re
import threading
import time
import uuid
from dataclasses import dataclass, field
from typing import Protocol

from app.policy import CacheConfig
from app.router import RequestFeatures

EMBEDDING_DIM = 256
_TOKEN = re.compile(r"[a-z0-9]+")

# Personalized / time-sensitive requests must never be cached: the right
# answer depends on who asks or when they ask.
_PERSONALIZED = re.compile(
    r"\b(my|mine|me|i am|i'm)\b.*\b(account|order|booking|subscription|"
    r"address|balance|profile|password)\b|\bfor me personally\b",
    re.IGNORECASE,
)
_TIME_SENSITIVE = re.compile(
    r"\b(today|tonight|tomorrow|yesterday|latest|current|currently|now|"
    r"this week|breaking|live score|weather)\b",
    re.IGNORECASE,
)


def embed(text: str) -> list[float]:
    """Signed hashing embedding over word unigrams and bigrams."""
    tokens = _TOKEN.findall(text.lower())
    features = tokens + [f"{a} {b}" for a, b in zip(tokens, tokens[1:], strict=False)]
    vector = [0.0] * EMBEDDING_DIM
    for feature in features:
        digest = hashlib.sha256(feature.encode()).digest()
        index = int.from_bytes(digest[:4], "big") % EMBEDDING_DIM
        sign = 1.0 if digest[4] % 2 == 0 else -1.0
        vector[index] += sign
    norm = math.sqrt(sum(v * v for v in vector)) or 1.0
    return [v / norm for v in vector]


def cosine(a: list[float], b: list[float]) -> float:
    return sum(x * y for x, y in zip(a, b, strict=True))


@dataclass
class CacheEntry:
    tenant: str
    task_type: str
    embedding: list[float]
    answer: str
    model: str
    tier: str
    created_at: float
    expires_at: float
    entry_id: str = field(default_factory=lambda: uuid.uuid4().hex)

    def to_json(self) -> str:
        return json.dumps(self.__dict__)

    @classmethod
    def from_json(cls, raw: str) -> CacheEntry:
        return cls(**json.loads(raw))


class CacheStore(Protocol):
    def put(self, entry: CacheEntry) -> None: ...
    def entries(self, tenant: str) -> list[CacheEntry]: ...


class InMemoryCacheStore:
    def __init__(self) -> None:
        self._by_tenant: dict[str, list[CacheEntry]] = {}
        self._lock = threading.Lock()

    def put(self, entry: CacheEntry) -> None:
        with self._lock:
            self._by_tenant.setdefault(entry.tenant, []).append(entry)

    def entries(self, tenant: str) -> list[CacheEntry]:
        with self._lock:
            return list(self._by_tenant.get(tenant, []))


class RedisCacheStore:
    """Redis-backed store: one key per entry with TTL, index set per tenant."""

    def __init__(self, client) -> None:
        self._redis = client

    @classmethod
    def from_url(cls, url: str) -> RedisCacheStore:
        import redis

        client = redis.Redis.from_url(url, socket_connect_timeout=2)
        client.ping()
        return cls(client)

    def _index_key(self, tenant: str) -> str:
        return f"cg:cache:index:{tenant}"

    def put(self, entry: CacheEntry) -> None:
        ttl = max(1, int(entry.expires_at - entry.created_at))
        key = f"cg:cache:{entry.tenant}:{entry.entry_id}"
        self._redis.set(key, entry.to_json(), ex=ttl)
        self._redis.sadd(self._index_key(entry.tenant), key)

    def entries(self, tenant: str) -> list[CacheEntry]:
        keys = self._redis.smembers(self._index_key(tenant))
        entries = []
        for key in keys:
            raw = self._redis.get(key)
            if raw is None:
                self._redis.srem(self._index_key(tenant), key)
                continue
            entries.append(
                CacheEntry.from_json(raw.decode() if isinstance(raw, bytes) else raw)
            )
        return entries


@dataclass
class CacheMetrics:
    hits: int = 0
    misses: int = 0
    bypasses: int = 0
    stores: int = 0
    _lock: threading.Lock = field(default_factory=threading.Lock)

    def snapshot(self) -> dict:
        with self._lock:
            lookups = self.hits + self.misses
            return {
                "hits": self.hits,
                "misses": self.misses,
                "bypasses": self.bypasses,
                "stores": self.stores,
                "hit_rate": self.hits / lookups if lookups else 0.0,
            }


class SemanticCache:
    def __init__(
        self,
        config: CacheConfig,
        store: CacheStore | None = None,
        clock=time.time,
    ) -> None:
        self._config = config
        self._store = store or InMemoryCacheStore()
        self._clock = clock
        self.metrics = CacheMetrics()

    def cacheable(self, prompt: str, features: RequestFeatures) -> bool:
        if not self._config.enabled:
            return False
        if set(features.risk_flags) & set(self._config.no_cache_risk_flags):
            return False
        return not (_PERSONALIZED.search(prompt) or _TIME_SENSITIVE.search(prompt))

    def ttl_for(self, task_type: str) -> int:
        return self._config.per_task_ttl_seconds.get(
            task_type, self._config.ttl_seconds
        )

    def lookup(
        self, *, tenant: str, prompt: str, features: RequestFeatures
    ) -> CacheEntry | None:
        if not self.cacheable(prompt, features):
            with self.metrics._lock:
                self.metrics.bypasses += 1
            return None
        query = embed(prompt)
        now = self._clock()
        best: CacheEntry | None = None
        best_similarity = -1.0
        try:
            candidates = self._store.entries(tenant)
        except Exception:
            candidates = []  # store failure degrades to a miss, never an error
        for entry in candidates:
            if entry.expires_at <= now:
                continue
            similarity = cosine(query, entry.embedding)
            if similarity > best_similarity:
                best, best_similarity = entry, similarity
        with self.metrics._lock:
            if best is not None and best_similarity >= self._config.similarity_threshold:
                self.metrics.hits += 1
                return best
            self.metrics.misses += 1
            return None

    def store(
        self,
        *,
        tenant: str,
        prompt: str,
        features: RequestFeatures,
        answer: str,
        model: str,
        tier: str,
    ) -> bool:
        """Store a verified answer. Returns False when not cacheable."""
        if not self.cacheable(prompt, features):
            return False
        now = self._clock()
        entry = CacheEntry(
            tenant=tenant,
            task_type=features.task_type,
            embedding=embed(prompt),
            answer=answer,
            model=model,
            tier=tier,
            created_at=now,
            expires_at=now + self.ttl_for(features.task_type),
        )
        try:
            self._store.put(entry)
        except Exception:
            return False
        with self.metrics._lock:
            self.metrics.stores += 1
        return True
