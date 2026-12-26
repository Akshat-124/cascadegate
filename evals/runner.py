"""Baseline comparison runner + cost/quality Pareto chart (#12).

Compares four strategies on the golden dataset:
always-cheap, always-frontier, rules router (single attempt), and the
cascade (router + verify + escalate). Metrics per strategy: quality
(pass rate), cost per 1K requests, p50/p95 latency, escalation rate,
failure rate.

One command reproduces the full comparison and chart:

    python -m evals.runner

Default providers are synthetic (see evals/synthetic.py): seeded,
offline, zero external calls. Results are written to evals/results/
with dataset version, size, date, and seed, and labelled synthetic.
Synthetic numbers demonstrate the harness; they are not measurements
of any real model and must never be quoted as such. Pricing comes from
the policy file's dated example pricing.
"""

from __future__ import annotations

import argparse
import asyncio
import json
import statistics
from dataclasses import dataclass, field
from datetime import date
from decimal import Decimal
from pathlib import Path

from app.accounting import UsageLedger
from app.cascade import Cascade
from app.policy import Policy, load_policy
from app.providers import ProviderError, ProviderMessage
from app.router import RouteDecision, RulesRouter
from evals.dataset import DatasetItem, load_dataset, load_meta
from evals.scoring import score_answer
from evals.synthetic import SyntheticProvider

RESULTS_DIR = Path(__file__).with_name("results")
STRATEGIES = ("always_cheap", "always_frontier", "rules_router", "cascade")


@dataclass
class RequestOutcome:
    item_id: str
    passed: bool
    cost_usd: Decimal
    latency_ms: float
    escalated: bool
    failed: bool  # provider error or final verification failure
    answer: str = ""


@dataclass
class StrategyResult:
    strategy: str
    outcomes: list[RequestOutcome] = field(default_factory=list)

    def metrics(self) -> dict:
        n = len(self.outcomes)
        latencies = sorted(o.latency_ms for o in self.outcomes)
        total_cost = sum((o.cost_usd for o in self.outcomes), Decimal(0))

        def percentile(p: float) -> float:
            if not latencies:
                return 0.0
            index = min(n - 1, max(0, int(round(p * (n - 1)))))
            return latencies[index]

        return {
            "strategy": self.strategy,
            "requests": n,
            "quality_pass_rate": sum(o.passed for o in self.outcomes) / n if n else 0.0,
            "cost_per_1k_requests_usd": float(total_cost) / n * 1000 if n else 0.0,
            "p50_latency_ms": statistics.median(latencies) if latencies else 0.0,
            "p95_latency_ms": percentile(0.95),
            "escalation_rate": (
                sum(o.escalated for o in self.outcomes) / n if n else 0.0
            ),
            "failure_rate": sum(o.failed for o in self.outcomes) / n if n else 0.0,
        }


async def _run_strategy(
    strategy: str,
    items: list[DatasetItem],
    policy: Policy,
    seed: int,
) -> StrategyResult:
    items_by_prompt = {item.prompt: item for item in items}
    providers = {
        tier: SyntheticProvider(tier, items_by_prompt, seed=seed)
        for tier in policy.tiers
    }
    ledger = UsageLedger(policy)
    router = RulesRouter(policy)
    # Single-attempt strategies reuse the cascade loop with a cap of 1.
    max_attempts = 3 if strategy == "cascade" else 1
    cascade = Cascade(
        providers=providers, policy=policy, ledger=ledger, max_attempts=max_attempts
    )
    result = StrategyResult(strategy=strategy)
    for item in items:
        messages = [ProviderMessage(role="user", content=item.prompt)]
        routed = router.decide(messages)
        if strategy == "always_cheap":
            decision = RouteDecision("cheap", policy.tier("cheap").model,
                                     "baseline", routed.features)
        elif strategy == "always_frontier":
            decision = RouteDecision("frontier", policy.tier("frontier").model,
                                     "baseline", routed.features)
        else:
            decision = routed
        try:
            outcome = await cascade.run(decision=decision, messages=messages)
        except ProviderError:
            result.outcomes.append(
                RequestOutcome(item.id, False, Decimal(0), 0.0, False, True)
            )
            continue
        result.outcomes.append(
            RequestOutcome(
                item_id=item.id,
                passed=score_answer(item, outcome.result.text),
                cost_usd=outcome.total_cost_usd,
                latency_ms=sum(a.latency_ms for a in outcome.attempts),
                escalated=outcome.escalated,
                failed=not outcome.verification.passed,
                answer=outcome.result.text,
            )
        )
    return result


def run_comparison(
    items: list[DatasetItem] | None = None,
    policy: Policy | None = None,
    seed: int = 42,
) -> dict[str, StrategyResult]:
    items = items if items is not None else load_dataset()
    policy = policy or load_policy(None)
    return {
        strategy: asyncio.run(_run_strategy(strategy, items, policy, seed))
        for strategy in STRATEGIES
    }


def write_pareto_chart(metrics: list[dict], path: Path, title_suffix: str) -> None:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, ax = plt.subplots(figsize=(7, 5))
    for row in metrics:
        ax.scatter(
            row["cost_per_1k_requests_usd"],
            row["quality_pass_rate"] * 100,
            s=90,
        )
        ax.annotate(
            row["strategy"],
            (row["cost_per_1k_requests_usd"], row["quality_pass_rate"] * 100),
            textcoords="offset points",
            xytext=(8, 8),
        )
    ax.set_xlabel("Cost per 1K requests (USD, example pricing)")
    ax.set_ylabel("Quality pass rate (%)")
    ax.set_title(f"Cost vs quality Pareto — {title_suffix}")
    ax.grid(True, alpha=0.3)
    fig.tight_layout()
    fig.savefig(path, format="svg")
    plt.close(fig)


def write_results(
    results: dict[str, StrategyResult],
    items: list[DatasetItem],
    out_dir: Path | None = None,
    seed: int = 42,
    run_date: date | None = None,
) -> dict:
    """Write results table (md+json) and Pareto chart (svg). Returns summary."""
    out_dir = out_dir or RESULTS_DIR
    out_dir.mkdir(parents=True, exist_ok=True)
    run_date = run_date or date.today()
    meta = load_meta()
    metrics = [results[s].metrics() for s in STRATEGIES]
    label = (
        f"SYNTHETIC/MOCK run — dataset {meta['version']}, "
        f"{len(items)} items, {run_date.isoformat()}, seed {seed}"
    )
    summary = {
        "kind": "synthetic/mock — not a measurement of any real model",
        "dataset_version": meta["version"],
        "dataset_size": len(items),
        "date": run_date.isoformat(),
        "seed": seed,
        "pricing": "example pricing from app/policy.yaml (dated there)",
        "strategies": metrics,
    }
    stem = f"{run_date.isoformat()}-synthetic-mock"
    (out_dir / f"{stem}.json").write_text(
        json.dumps(summary, indent=2) + "\n", encoding="utf-8"
    )
    write_pareto_chart(metrics, out_dir / "pareto-synthetic.svg", label)

    lines = [
        f"# Baseline comparison — {label}",
        "",
        "> **Synthetic/mock results.** Providers are seeded synthetic "
        "stand-ins (evals/synthetic.py) with an invented quality model; "
        "pricing is the policy file's dated example pricing. These "
        "numbers demonstrate the harness and must not be quoted as "
        "real model quality or real cost savings.",
        "",
        f"- Dataset: `{meta['version']}`, {len(items)} items",
        f"- Date: {run_date.isoformat()} · Seed: {seed}",
        "- Chart: `pareto-synthetic.svg`",
        "",
        "| Strategy | Quality pass rate | Cost / 1K requests (USD) | "
        "p50 latency (ms) | p95 latency (ms) | Escalation rate | Failure rate |",
        "|---|---|---|---|---|---|---|",
    ]
    for row in metrics:
        lines.append(
            f"| {row['strategy']} | {row['quality_pass_rate']:.3f} | "
            f"{row['cost_per_1k_requests_usd']:.4f} | "
            f"{row['p50_latency_ms']:.0f} | {row['p95_latency_ms']:.0f} | "
            f"{row['escalation_rate']:.3f} | {row['failure_rate']:.3f} |"
        )
    # Human spot-check sample: rubric-scored items with the cascade's
    # synthetic answer and the keyword-proxy verdict, for a human to
    # confirm the proxy is not lying.
    cascade_answers = {o.item_id: o for o in results["cascade"].outcomes}
    rubric_items = [i for i in items if i.expected.type == "rubric"][:10]
    lines += [
        "",
        "## Human spot-check sample (rubric items, cascade strategy)",
        "",
        "Keyword-proxy verdicts below; a human should confirm a sample "
        "before trusting rubric scores on real runs.",
        "",
        "| Item | Category | Proxy verdict | Human verdict |",
        "|---|---|---|---|",
    ]
    for item in rubric_items:
        outcome = cascade_answers.get(item.id)
        verdict = "pass" if outcome and outcome.passed else "fail"
        lines.append(f"| {item.id} | {item.category} | {verdict} |  |")
    lines.append("")
    (out_dir / f"{stem}.md").write_text("\n".join(lines), encoding="utf-8")
    return summary


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--out-dir", type=Path, default=None)
    args = parser.parse_args()
    items = load_dataset()
    results = run_comparison(items=items, seed=args.seed)
    summary = write_results(results, items, out_dir=args.out_dir, seed=args.seed)
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
