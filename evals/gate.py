"""CI eval gate skeleton (#10).

A small, deterministic regression gate that runs in CI with zero
external calls: fixed routing expectations, verifier expectations, and
scripted cascade scenarios through the mock providers. If a routing
rule or verifier check regresses, the gate fails and CI goes red.

This is the skeleton the golden-dataset harness (#11/#12) grows into:
same shape (scenarios -> checks -> pass/fail summary), bigger dataset.

Run it directly:

    python -m evals.gate

Exit code 0 means every check passed; 1 means a regression. Output is
JSON and labelled synthetic/mock — these are behaviour checks, not
quality or cost measurements.
"""

from __future__ import annotations

import asyncio
import json
import sys
from dataclasses import dataclass

from app.accounting import UsageLedger
from app.cascade import Cascade
from app.policy import load_policy
from app.providers import MockBehavior, MockProvider, ProviderMessage
from app.router import RulesRouter
from app.verifier import verify_answer


@dataclass(frozen=True)
class RoutingScenario:
    prompt: str
    expected_tier: str


@dataclass(frozen=True)
class VerifierScenario:
    answer: str
    requires_json: bool
    expected_pass: bool


# Fixed expectations. Changing one of these is a deliberate behaviour
# change and should be reviewed like code.
ROUTING_SCENARIOS: tuple[RoutingScenario, ...] = (
    RoutingScenario("What is the capital of Japan?", "cheap"),
    RoutingScenario("Translate 'good morning' to French.", "cheap"),
    RoutingScenario("Write a Python function to reverse a string.", "mid"),
    RoutingScenario("Calculate 15% of 240.", "mid"),
    RoutingScenario("List three colors, return only JSON.", "mid"),
    RoutingScenario("I have a fever and a headache, what medicine should I take?", "frontier"),
    RoutingScenario("Should I invest my savings in this stock portfolio?", "frontier"),
    RoutingScenario("Review this contract for liability clauses.", "frontier"),
)

VERIFIER_SCENARIOS: tuple[VerifierScenario, ...] = (
    VerifierScenario("Paris is the capital of France.", False, True),
    VerifierScenario("", False, False),
    VerifierScenario("I'm sorry, but I can't help with that.", False, False),
    VerifierScenario('{"colors": ["red", "blue"]}', True, True),
    VerifierScenario('{"answer": "broken", ', True, False),
)


def _check_routing(scenarios: tuple[RoutingScenario, ...]) -> list[dict]:
    policy = load_policy(None)
    router = RulesRouter(policy)
    checks = []
    for scenario in scenarios:
        decision = router.decide(
            [ProviderMessage(role="user", content=scenario.prompt)]
        )
        checks.append(
            {
                "check": "routing",
                "expected_tier": scenario.expected_tier,
                "actual_tier": decision.tier,
                "passed": decision.tier == scenario.expected_tier,
            }
        )
    return checks


def _check_verifier(scenarios: tuple[VerifierScenario, ...]) -> list[dict]:
    checks = []
    for scenario in scenarios:
        result = verify_answer(
            scenario.answer, requires_json=scenario.requires_json
        )
        checks.append(
            {
                "check": "verifier",
                "expected_pass": scenario.expected_pass,
                "actual_pass": result.passed,
                "failures": list(result.failures),
                "passed": result.passed == scenario.expected_pass,
            }
        )
    return checks


def _check_cascade() -> list[dict]:
    """Scripted mock scenarios: escalation and provider-failure recovery."""
    policy = load_policy(None)
    router = RulesRouter(policy)

    def run(scripts: dict[str, list[MockBehavior]], prompt: str):
        providers = {
            tier: MockProvider(
                name=f"mock-{tier}", model=f"mock-{tier}", script=scripts.get(tier, [])
            )
            for tier in policy.tiers
        }
        cascade = Cascade(
            providers=providers, policy=policy, ledger=UsageLedger(policy)
        )
        messages = [ProviderMessage(role="user", content=prompt)]
        return asyncio.run(
            cascade.run(decision=router.decide(messages), messages=messages)
        )

    checks = []
    # Malformed JSON at mid escalates to frontier, which answers validly.
    outcome = run(
        {
            "mid": [MockBehavior(kind="malformed_json")],
            "frontier": [MockBehavior(text='{"colors": ["red", "blue", "green"]}')],
        },
        "List three colors, return only JSON.",
    )
    checks.append(
        {
            "check": "cascade_escalation",
            "trace": outcome.trace,
            "passed": outcome.escalated
            and outcome.final_tier == "frontier"
            and outcome.verification.passed,
        }
    )
    # Cheap provider timeout recovers at mid with no user-facing error.
    outcome = run(
        {
            "cheap": [MockBehavior(kind="timeout")],
            "mid": [MockBehavior(text="Tokyo.")],
        },
        "What is the capital of Japan?",
    )
    checks.append(
        {
            "check": "cascade_provider_failure_recovery",
            "trace": outcome.trace,
            "passed": outcome.final_tier == "mid" and outcome.verification.passed,
        }
    )
    return checks


def run_gate(
    routing_scenarios: tuple[RoutingScenario, ...] = ROUTING_SCENARIOS,
    verifier_scenarios: tuple[VerifierScenario, ...] = VERIFIER_SCENARIOS,
) -> dict:
    """Run every gate check and return a JSON-serialisable summary."""
    checks = (
        _check_routing(routing_scenarios)
        + _check_verifier(verifier_scenarios)
        + _check_cascade()
    )
    failed = [c for c in checks if not c["passed"]]
    return {
        "gate": "cascadegate-eval-gate",
        "kind": "synthetic/mock behaviour checks; not quality or cost measurements",
        "checks_run": len(checks),
        "checks_failed": len(failed),
        "passed": not failed,
        "failures": failed,
    }


def main() -> int:
    summary = run_gate()
    print(json.dumps(summary, indent=2))
    return 0 if summary["passed"] else 1


if __name__ == "__main__":
    sys.exit(main())
