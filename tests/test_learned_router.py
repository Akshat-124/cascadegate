"""Learned router tests (#15): artifact, skew, guardrail, fallback, shadow."""

import json

import pytest
from fastapi.testclient import TestClient

import app.main as main
from app.learned_router import LearnedRouter, LearnedRouterError
from app.policy import load_policy
from app.providers import ProviderMessage
from evals.dataset import load_dataset, load_meta
from evals.train_router import (
    cheapest_passing_label,
    export_artifact,
    stratified_split,
    tier_outcomes,
    train_pipeline,
)

policy = load_policy(None)
client = TestClient(main.app)


def test_committed_artifact_loads_and_predicts() -> None:
    learned = LearnedRouter.from_path(None, policy)
    assert learned.version == "learned-router-v1"
    tier = learned.predict_tier("What is the capital of Japan?")
    assert tier in {"cheap", "mid", "frontier"}


def test_risk_guardrail_overrides_model() -> None:
    learned = LearnedRouter.from_path(None, policy)
    decision = learned.decide(
        [ProviderMessage(
            role="user",
            content="I have a fever, what medicine dosage should I take?",
        )]
    )
    assert decision.tier == "frontier"
    assert "risk" in decision.reason


def test_missing_or_corrupt_artifact_raises(tmp_path) -> None:
    with pytest.raises(LearnedRouterError):
        LearnedRouter.from_path(tmp_path / "nope.json", policy)
    corrupt = tmp_path / "corrupt.json"
    corrupt.write_text("{not json")
    with pytest.raises(LearnedRouterError):
        LearnedRouter.from_path(corrupt, policy)
    wrong_shape = tmp_path / "wrong.json"
    wrong_shape.write_text(json.dumps({"version": "x"}))
    with pytest.raises(LearnedRouterError):
        LearnedRouter.from_path(wrong_shape, policy)


def test_train_serve_skew_predictions_match_sklearn() -> None:
    items = load_dataset()
    outcomes = tier_outcomes(items, seed=42)
    labels = {i.id: cheapest_passing_label(outcomes[i.id]) for i in items}
    train_items, test_items = stratified_split(items, seed=42)
    # Held-out prompts are never trained on.
    assert not {i.id for i in train_items} & {i.id for i in test_items}
    pipeline = train_pipeline(
        [i.prompt for i in train_items], [labels[i.id] for i in train_items]
    )
    artifact = export_artifact(pipeline, load_meta(), seed=42)
    served = LearnedRouter(artifact, policy)
    for item in test_items:
        sklearn_tier = str(pipeline.predict([item.prompt])[0])
        assert served.predict_tier(item.prompt) == sklearn_tier, item.id


def test_shadow_mode_records_agreement_without_changing_decision(monkeypatch) -> None:
    learned = LearnedRouter.from_path(None, policy)
    monkeypatch.setattr(main, "learned_router", learned)
    monkeypatch.setattr(main, "router_mode", "shadow")
    monkeypatch.setattr(main, "shadow_metrics", {"total": 0, "agree": 0})
    response = client.post(
        "/v1/chat/completions",
        json={"model": "cascadegate/auto",
              "messages": [{"role": "user",
                            "content": "What is the capital of Japan?"}]},
        headers={"X-Tenant-Id": "shadow-tenant"},
    )
    assert response.status_code == 200
    assert response.headers["X-Router-Mode"] == "shadow"
    assert response.headers["X-Route-Tier"] == "cheap"  # rules decision served
    assert response.headers["X-Shadow-Route-Tier"] in {"cheap", "mid", "frontier"}
    metrics = client.get("/v1/router/metrics").json()
    assert metrics["mode"] == "shadow"
    assert metrics["shadow_total"] == 1
    assert metrics["learned_router_version"] == "learned-router-v1"


def test_default_mode_is_rules() -> None:
    metrics = client.get("/v1/router/metrics").json()
    assert metrics["mode"] == "rules"


def test_comparison_results_published_with_synthetic_label() -> None:
    from evals.train_router import RESULTS_PATH

    text = RESULTS_PATH.read_text()
    assert "SYNTHETIC" in text
    assert "held-out" in text
    assert "rules (v1)" in text and "learned (v2)" in text
    assert "golden-v1" in text
