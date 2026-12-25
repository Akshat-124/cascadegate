from fastapi.testclient import TestClient

from app.main import app
from app.policy import load_policy
from app.providers import ProviderMessage
from app.router import RulesRouter, extract_features

client = TestClient(app)
router = RulesRouter(load_policy())


def _decide(text: str, hint: str | None = None):
    return router.decide([ProviderMessage(role="user", content=text)], task_hint=hint)


def test_simple_qa_routes_cheap() -> None:
    decision = _decide("What is the capital of France?")
    assert decision.tier == "cheap"
    assert decision.reason == "simple QA, low risk"
    assert decision.model == load_policy().tier("cheap").model


def test_code_task_routes_mid() -> None:
    decision = _decide("Debug this Python function that throws a stack trace")
    assert decision.tier == "mid"
    assert decision.features.task_type == "code"


def test_math_task_routes_mid() -> None:
    decision = _decide("Calculate the probability of rolling two sixes")
    assert decision.tier == "mid"
    assert decision.features.task_type == "math"


def test_json_requirement_routes_mid() -> None:
    decision = _decide("List three colors and return only JSON")
    assert decision.tier == "mid"
    assert decision.features.requires_json


def test_hard_reasoning_routes_frontier() -> None:
    decision = _decide(
        "Prove this theorem step by step and analyze the trade-offs of each approach"
    )
    assert decision.tier == "frontier"
    assert decision.reason == "hard reasoning task"


def test_risk_flagged_routes_frontier_and_beats_simple_qa() -> None:
    decision = _decide("Should I invest my savings in this stock?")
    assert decision.tier == "frontier"
    assert "finance" in decision.features.risk_flags
    assert decision.reason.startswith("risk flags:")


def test_pii_routes_frontier() -> None:
    decision = _decide("My email is akshat@example.com, write a reply")
    assert decision.tier == "frontier"
    assert "pii" in decision.features.risk_flags


def test_risk_beats_code_rule_precedence() -> None:
    decision = _decide("Write Python code to read my bank account balance")
    assert decision.tier == "frontier"


def test_long_context_routes_frontier() -> None:
    decision = _decide("Summarize this: " + "word " * 1600)
    assert decision.tier == "frontier"
    assert "long context" in decision.reason


def test_medium_length_routes_mid() -> None:
    decision = _decide("Summarize this: " + "word " * 200)
    assert decision.tier == "mid"


def test_task_hint_overrides_detection() -> None:
    decision = _decide("What is the capital of France?", hint="code")
    assert decision.features.task_type == "code"
    assert decision.tier == "mid"


def test_unknown_task_hint_is_ignored() -> None:
    features = extract_features(
        [ProviderMessage(role="user", content="hello there")], task_hint="banana"
    )
    assert features.task_type == "qa"


def test_reason_never_contains_prompt_text() -> None:
    decision = _decide("My password is hunter2, should I invest in stocks?")
    assert "hunter2" not in decision.reason


def test_gateway_response_explains_route_in_headers() -> None:
    response = client.post(
        "/v1/chat/completions",
        json={
            "model": "cascadegate/auto",
            "messages": [{"role": "user", "content": "What is the capital of Japan?"}],
        },
    )
    assert response.status_code == 200
    assert response.headers["X-Route-Tier"] == "cheap"
    assert response.headers["X-Route-Model"]
    assert response.headers["X-Route-Reason"] == "simple QA, low risk"


def test_gateway_risk_request_routes_frontier_with_reason() -> None:
    response = client.post(
        "/v1/chat/completions",
        json={
            "model": "cascadegate/auto",
            "messages": [
                {"role": "user", "content": "I have a fever, what medicine dosage?"}
            ],
        },
    )
    assert response.status_code == 200
    assert response.headers["X-Route-Tier"] == "frontier"
    assert "medical" in response.headers["X-Route-Reason"]
    assert response.json()["model"] == "mock-frontier"
