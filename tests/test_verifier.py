import time

from fastapi.testclient import TestClient

from app.main import app
from app.verifier import verify_answer

client = TestClient(app)


def test_plain_answer_passes() -> None:
    result = verify_answer("Paris is the capital of France.")
    assert result.passed
    assert result.failures == ()


def test_empty_answer_fails_with_code() -> None:
    result = verify_answer("   ")
    assert not result.passed
    assert "empty_answer" in result.failures


def test_refusal_fails_with_code() -> None:
    result = verify_answer("I'm sorry, but I can't help with that.")
    assert not result.passed
    assert "refusal_detected" in result.failures


def test_non_refusal_sorry_passes() -> None:
    result = verify_answer("Sorry for the delay — here is the answer: 42.")
    assert result.passed


def test_valid_json_passes() -> None:
    result = verify_answer('{"colors": ["red", "blue"]}', requires_json=True)
    assert result.passed


def test_malformed_json_fails_with_code() -> None:
    # The mock provider's malformed_json mode produces exactly this shape.
    result = verify_answer('{"answer": "broken", ', requires_json=True)
    assert not result.passed
    assert "invalid_json" in result.failures


def test_schema_match_passes() -> None:
    schema = {
        "type": "object",
        "required": ["name", "age"],
        "properties": {"name": {"type": "string"}, "age": {"type": "integer"}},
    }
    assert verify_answer('{"name": "Akshat", "age": 24}', json_schema=schema).passed


def test_schema_mismatch_fails_with_code() -> None:
    schema = {
        "type": "object",
        "required": ["name", "age"],
        "properties": {"age": {"type": "integer"}},
    }
    missing = verify_answer('{"name": "Akshat"}', json_schema=schema)
    assert "schema_mismatch" in missing.failures
    wrong_type = verify_answer('{"name": "Akshat", "age": "old"}', json_schema=schema)
    assert "schema_mismatch" in wrong_type.failures


def test_length_bounds() -> None:
    assert "too_short" in verify_answer("hi", min_chars=10).failures
    assert verify_answer("hello there, this is long enough", min_chars=10).passed
    assert "too_long" in verify_answer("x" * 100, max_chars=50).failures
    assert verify_answer("short", max_chars=50).passed


def test_required_format_number() -> None:
    assert verify_answer("42.5", required_format="number").passed
    assert "format_mismatch" in verify_answer(
        "The answer is 42", required_format="number"
    ).failures


def test_required_format_list() -> None:
    assert verify_answer("- one\n- two\n- three", required_format="list").passed
    assert "format_mismatch" in verify_answer(
        "one, two, three", required_format="list"
    ).failures


def test_must_contain() -> None:
    assert verify_answer("The capital is Paris.", must_contain=["Paris"]).passed
    assert "missing_required_content" in verify_answer(
        "The capital is London.", must_contain=["Paris"]
    ).failures


def test_failure_codes_are_structured_not_free_text() -> None:
    result = verify_answer("", requires_json=True)
    assert set(result.failures) <= {
        "empty_answer",
        "refusal_detected",
        "invalid_json",
        "schema_mismatch",
        "too_short",
        "too_long",
        "format_mismatch",
        "missing_required_content",
    }
    assert all(" " not in code for code in result.failures)


def test_verifier_overhead_under_10ms() -> None:
    text = '{"name": "Akshat", "age": 24, "skills": ["python", "devops"]}'
    schema = {"type": "object", "required": ["name"]}
    iterations = 1000
    started = time.perf_counter()
    for _ in range(iterations):
        verify_answer(text, requires_json=True, json_schema=schema)
    avg_ms = (time.perf_counter() - started) * 1000 / iterations
    assert avg_ms < 10


def test_gateway_sets_verification_header() -> None:
    response = client.post(
        "/v1/chat/completions",
        json={
            "model": "cascadegate/auto",
            "messages": [{"role": "user", "content": "What is the capital of Japan?"}],
        },
    )
    assert response.status_code == 200
    assert response.headers["X-Verification"] == "pass"


def test_gateway_json_request_with_non_json_answer_fails_verification() -> None:
    # Mock answers in prose; a JSON-required request must fail verification
    # (escalation on this signal is Issue #9).
    response = client.post(
        "/v1/chat/completions",
        json={
            "model": "cascadegate/auto",
            "messages": [
                {"role": "user", "content": "List three colors, return only JSON"}
            ],
        },
    )
    assert response.status_code == 200
    assert response.headers["X-Verification"] == "fail"
    assert "invalid_json" in response.headers["X-Verification-Failures"]
