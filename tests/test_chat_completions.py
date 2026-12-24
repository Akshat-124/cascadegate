from fastapi.testclient import TestClient

from app.main import app

client = TestClient(app)

VALID_PAYLOAD = {
    "model": "cascadegate/auto",
    "messages": [
        {"role": "system", "content": "You are a helpful assistant."},
        {"role": "user", "content": "Say hello."},
    ],
    "temperature": 0.7,
    "max_tokens": 128,
}


def test_chat_completion_matches_openai_shape() -> None:
    response = client.post("/v1/chat/completions", json=VALID_PAYLOAD)
    assert response.status_code == 200
    body = response.json()
    assert body["id"].startswith("chatcmpl-")
    assert body["object"] == "chat.completion"
    # Served by the deterministic mock provider until routing lands (#5/#6).
    assert body["model"] == "mock-model"
    assert isinstance(body["created"], int)
    choice = body["choices"][0]
    assert choice["index"] == 0
    assert choice["message"]["role"] == "assistant"
    assert choice["message"]["content"]
    assert choice["finish_reason"] == "stop"
    usage = body["usage"]
    assert usage["total_tokens"] == usage["prompt_tokens"] + usage["completion_tokens"]
    assert usage["prompt_tokens"] > 0


def test_every_response_carries_request_id() -> None:
    response = client.post("/v1/chat/completions", json=VALID_PAYLOAD)
    assert response.headers["X-Request-Id"].startswith("req_")

    custom = client.get("/healthz", headers={"X-Request-Id": "req_custom123"})
    assert custom.headers["X-Request-Id"] == "req_custom123"


def test_invalid_request_returns_standard_error_envelope() -> None:
    response = client.post(
        "/v1/chat/completions",
        json={"model": "cascadegate/auto", "messages": []},
    )
    assert response.status_code == 400
    error = response.json()["error"]
    assert error["type"] == "invalid_request_error"
    assert error["code"] == "invalid_request"
    assert error["param"] == "messages"
    assert error["message"]
    assert response.headers["X-Request-Id"]


def test_invalid_role_and_temperature_are_rejected() -> None:
    bad_role = client.post(
        "/v1/chat/completions",
        json={
            "model": "cascadegate/auto",
            "messages": [{"role": "superuser", "content": "hi"}],
        },
    )
    assert bad_role.status_code == 400
    assert bad_role.json()["error"]["param"] == "messages.0.role"

    bad_temperature = client.post(
        "/v1/chat/completions",
        json={**VALID_PAYLOAD, "temperature": 3.5},
    )
    assert bad_temperature.status_code == 400
    assert bad_temperature.json()["error"]["param"] == "temperature"


def test_streaming_is_rejected_explicitly() -> None:
    response = client.post(
        "/v1/chat/completions",
        json={**VALID_PAYLOAD, "stream": True},
    )
    assert response.status_code == 400
    assert "Streaming is not supported" in response.json()["error"]["message"]


def test_unknown_fields_from_sdk_clients_are_ignored() -> None:
    response = client.post(
        "/v1/chat/completions",
        json={**VALID_PAYLOAD, "user": "user-123", "seed": 42},
    )
    assert response.status_code == 200
