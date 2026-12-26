"""Semantic cache tests (#13): safety exclusions first, then hits."""

import fakeredis
import pytest
from fastapi.testclient import TestClient

import app.main as main
from app.cache import (
    InMemoryCacheStore,
    RedisCacheStore,
    SemanticCache,
    cosine,
    embed,
)
from app.cascade import Cascade
from app.policy import load_policy
from app.providers import MockBehavior, MockProvider, ProviderMessage
from app.router import RulesRouter

policy = load_policy(None)
router = RulesRouter(policy)
client = TestClient(main.app)


def features(prompt: str):
    return router.decide([ProviderMessage(role="user", content=prompt)]).features


def make_cache(**kwargs) -> SemanticCache:
    return SemanticCache(policy.cache, store=InMemoryCacheStore(), **kwargs)


def store(cache: SemanticCache, prompt: str, tenant: str = "t1") -> bool:
    return cache.store(
        tenant=tenant,
        prompt=prompt,
        features=features(prompt),
        answer="Tokyo.",
        model="mock-cheap",
        tier="cheap",
    )


def lookup(cache: SemanticCache, prompt: str, tenant: str = "t1"):
    return cache.lookup(tenant=tenant, prompt=prompt, features=features(prompt))


def test_embedding_identical_text_similarity_one() -> None:
    vector = embed("What is the capital of Japan?")
    assert cosine(vector, vector) == pytest.approx(1.0)
    other = embed("Write a Python function to sort a list.")
    assert cosine(vector, other) < policy.cache.similarity_threshold


def test_cache_hit_on_same_and_paraphrased_prompt() -> None:
    cache = make_cache()
    assert store(cache, "What is the capital of Japan?")
    hit = lookup(cache, "What is the capital of Japan?")
    assert hit is not None and hit.answer == "Tokyo."
    paraphrase = lookup(cache, "What is the capital of Japan please?")
    assert paraphrase is not None
    assert cache.metrics.snapshot()["hits"] == 2


def test_cache_miss_on_different_question() -> None:
    cache = make_cache()
    store(cache, "What is the capital of Japan?")
    assert lookup(cache, "How do I bake sourdough bread at home?") is None
    assert cache.metrics.snapshot()["misses"] == 1


def test_risk_flagged_requests_never_cached_or_served() -> None:
    cache = make_cache()
    medical = "I have a fever, what medicine dosage should I take?"
    assert store(cache, medical) is False
    assert lookup(cache, medical) is None
    finance = "Should I invest in this stock portfolio?"
    assert store(cache, finance) is False
    assert lookup(cache, finance) is None
    assert cache.metrics.snapshot()["stores"] == 0
    assert cache.metrics.snapshot()["bypasses"] == 2


def test_personalized_and_time_sensitive_bypass() -> None:
    cache = make_cache()
    assert store(cache, "What is the status of my order?") is False
    assert store(cache, "What is the weather today?") is False
    assert lookup(cache, "What is the latest news?") is None


def test_tenant_isolation() -> None:
    cache = make_cache()
    store(cache, "What is the capital of Japan?", tenant="tenant-a")
    assert lookup(cache, "What is the capital of Japan?", tenant="tenant-b") is None
    assert lookup(cache, "What is the capital of Japan?", tenant="tenant-a") is not None


def test_ttl_expiry_with_fake_clock() -> None:
    now = [1000.0]
    cache = make_cache(clock=lambda: now[0])
    store(cache, "What is the capital of Japan?")
    assert lookup(cache, "What is the capital of Japan?") is not None
    now[0] += policy.cache.ttl_seconds + 1
    assert lookup(cache, "What is the capital of Japan?") is None


def test_per_task_ttl() -> None:
    cache = make_cache()
    assert cache.ttl_for("json") == policy.cache.per_task_ttl_seconds["json"]
    assert cache.ttl_for("unknown-task") == policy.cache.ttl_seconds


def test_redis_store_round_trip_and_tenant_isolation() -> None:
    store_backend = RedisCacheStore(fakeredis.FakeRedis())
    cache = SemanticCache(policy.cache, store=store_backend)
    assert store(cache, "What is the capital of Japan?", tenant="redis-a")
    hit = lookup(cache, "What is the capital of Japan?", tenant="redis-a")
    assert hit is not None and hit.answer == "Tokyo."
    assert lookup(cache, "What is the capital of Japan?", tenant="redis-b") is None


def test_store_failure_degrades_to_miss() -> None:
    class BrokenStore:
        def put(self, entry):
            raise ConnectionError("redis down")

        def entries(self, tenant):
            raise ConnectionError("redis down")

    cache = SemanticCache(policy.cache, store=BrokenStore())
    assert store(cache, "What is the capital of Japan?") is False
    assert lookup(cache, "What is the capital of Japan?") is None


@pytest.fixture
def scripted(monkeypatch):
    def install(scripts):
        providers = {
            tier: MockProvider(
                name=f"mock-{tier}", model=f"mock-{tier}",
                script=scripts.get(tier, []),
            )
            for tier in main.policy.tiers
        }
        monkeypatch.setattr(
            main, "cascade",
            Cascade(providers=providers, policy=main.policy, ledger=main.ledger),
        )
        return providers

    return install


def chat(prompt: str, tenant: str = "cache-tenant"):
    return client.post(
        "/v1/chat/completions",
        json={"model": "cascadegate/auto",
              "messages": [{"role": "user", "content": prompt}]},
        headers={"X-Tenant-Id": tenant},
    )


def test_gateway_second_identical_request_is_cache_hit(scripted) -> None:
    providers = scripted({"cheap": [MockBehavior(text="Tokyo.")]})
    first = chat("What is the capital of Japan?")
    assert first.headers["X-Cache"] == "miss"
    second = chat("What is the capital of Japan?")
    assert second.status_code == 200
    assert second.headers["X-Cache"] == "hit"
    assert second.headers["X-Cost-Estimate"] == "0"
    assert second.headers["X-Attempts"] == "0"
    assert second.json()["choices"][0]["message"]["content"] == "Tokyo."
    # Provider was called once; the hit skipped the cascade entirely.
    assert len(providers["cheap"].calls) == 1
    metrics = client.get("/v1/cache/metrics").json()
    assert metrics["hits"] >= 1
    assert 0.0 < metrics["hit_rate"] <= 1.0


def test_gateway_risk_flagged_request_bypasses_cache(scripted) -> None:
    providers = scripted(
        {"frontier": [MockBehavior(text="See a doctor."),
                      MockBehavior(text="See a doctor.")]}
    )
    prompt = "I have a fever, what medicine dosage should I take?"
    first = chat(prompt, tenant="risk-tenant")
    second = chat(prompt, tenant="risk-tenant")
    assert first.headers["X-Cache"] == "bypass"
    assert second.headers["X-Cache"] == "bypass"
    assert len(providers["frontier"].calls) == 2


def test_gateway_unverified_answer_is_not_cached(scripted) -> None:
    # JSON request where every tier answers malformed JSON: final
    # verification fails, so nothing may enter the cache.
    scripted({
        "mid": [MockBehavior(kind="malformed_json"),
                MockBehavior(kind="malformed_json")],
        "frontier": [MockBehavior(kind="malformed_json"),
                     MockBehavior(kind="malformed_json")],
    })
    prompt = "List three colors, return only JSON."
    first = chat(prompt, tenant="poison-tenant")
    assert first.headers["X-Verification"] == "fail"
    second = chat(prompt, tenant="poison-tenant")
    assert second.headers["X-Cache"] == "miss"
