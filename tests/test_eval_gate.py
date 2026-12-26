"""The CI eval gate (#10) must pass on the shipped rules and fail on
a deliberately broken expectation — that is what makes CI a gate."""

from evals.gate import RoutingScenario, VerifierScenario, run_gate


def test_eval_gate_passes_on_shipped_rules() -> None:
    summary = run_gate()
    assert summary["passed"], summary["failures"]
    assert summary["checks_run"] >= 15
    assert "synthetic" in summary["kind"]


def test_eval_gate_fails_on_broken_routing_expectation() -> None:
    # Simulates a routing regression: risk-flagged medical request
    # expected at cheap. The gate must catch the mismatch.
    summary = run_gate(
        routing_scenarios=(
            RoutingScenario("I have a fever, what medicine should I take?", "cheap"),
        )
    )
    assert not summary["passed"]
    assert summary["checks_failed"] >= 1


def test_eval_gate_fails_on_broken_verifier_expectation() -> None:
    summary = run_gate(
        verifier_scenarios=(VerifierScenario("", False, True),)
    )
    assert not summary["passed"]
