from pathlib import Path

import pytest
import yaml
from fastapi.testclient import TestClient

from app.main import app
from app.policy import DEFAULT_POLICY_PATH, PolicyError, load_policy

client = TestClient(app)


def _default_policy_dict() -> dict:
    return yaml.safe_load(DEFAULT_POLICY_PATH.read_text(encoding="utf-8"))


def _write_policy(tmp_path: Path, data: dict) -> Path:
    path = tmp_path / "policy.yaml"
    path.write_text(yaml.safe_dump(data), encoding="utf-8")
    return path


def test_default_policy_loads_with_all_tiers() -> None:
    policy = load_policy()
    assert set(policy.tiers) == {"cheap", "mid", "frontier"}
    assert policy.routing.default_tier == "cheap"
    assert policy.routing.escalation_order == ["cheap", "mid", "frontier"]
    for tier in policy.tiers.values():
        assert tier.pricing.as_of is not None
        assert tier.pricing.input_per_1m_tokens >= 0


def test_policy_change_needs_no_code_change(tmp_path: Path) -> None:
    data = _default_policy_dict()
    data["tiers"]["cheap"]["model"] = "some-other-model"
    data["slo"]["max_latency_ms"] = 1234
    policy = load_policy(_write_policy(tmp_path, data))
    assert policy.tier("cheap").model == "some-other-model"
    assert policy.slo.max_latency_ms == 1234


def test_missing_file_fails_fast_with_clear_error(tmp_path: Path) -> None:
    with pytest.raises(PolicyError, match="not found"):
        load_policy(tmp_path / "does-not-exist.yaml")


def test_missing_required_tier_is_rejected(tmp_path: Path) -> None:
    data = _default_policy_dict()
    del data["tiers"]["frontier"]
    with pytest.raises(PolicyError, match="frontier"):
        load_policy(_write_policy(tmp_path, data))


def test_unknown_escalation_tier_is_rejected(tmp_path: Path) -> None:
    data = _default_policy_dict()
    data["routing"]["escalation_order"] = ["cheap", "turbo"]
    with pytest.raises(PolicyError, match="turbo"):
        load_policy(_write_policy(tmp_path, data))


def test_negative_pricing_is_rejected(tmp_path: Path) -> None:
    data = _default_policy_dict()
    data["tiers"]["mid"]["pricing"]["input_per_1m_tokens"] = -1
    with pytest.raises(PolicyError, match="input_per_1m_tokens"):
        load_policy(_write_policy(tmp_path, data))


def test_unknown_top_level_key_is_rejected(tmp_path: Path) -> None:
    data = _default_policy_dict()
    data["surprise"] = True
    with pytest.raises(PolicyError, match="surprise"):
        load_policy(_write_policy(tmp_path, data))


def test_policy_endpoint_exposes_summary_without_secrets() -> None:
    response = client.get("/v1/policy")
    assert response.status_code == 200
    body = response.json()
    assert set(body["tiers"]) == {"cheap", "mid", "frontier"}
    assert body["tiers"]["cheap"]["pricing"]["as_of"]
    assert body["routing"]["escalation_order"] == ["cheap", "mid", "frontier"]
    assert "api_key" not in response.text
    assert response.headers["X-Request-Id"]
