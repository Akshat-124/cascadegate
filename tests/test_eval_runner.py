"""Eval runner tests (#12): scoring, synthetic determinism, labelling."""

import asyncio
import json

from app.providers import CompletionRequest, ProviderMessage
from evals.dataset import load_dataset
from evals.runner import STRATEGIES, run_comparison, write_results
from evals.scoring import score_answer
from evals.synthetic import SyntheticProvider, correct_answer, wrong_answer

items = load_dataset()
by_category = {}
for item in items:
    by_category.setdefault(item.category, item)


def test_scoring_accepts_correct_and_rejects_wrong_per_type() -> None:
    for item in items:
        assert score_answer(item, correct_answer(item)), item.id
        assert not score_answer(item, wrong_answer(item)), item.id


def test_synthetic_provider_is_deterministic() -> None:
    item = by_category["simple_qa"]
    provider = SyntheticProvider("cheap", {item.prompt: item}, seed=7)
    request = CompletionRequest(
        model="synthetic-cheap",
        messages=[ProviderMessage(role="user", content=item.prompt)],
    )
    first = asyncio.run(provider.complete(request))
    second = asyncio.run(provider.complete(request))
    assert first.text == second.text
    assert first.latency_ms == second.latency_ms
    assert first.provider == "synthetic-cheap"


def test_runner_compares_all_strategies_with_metrics() -> None:
    subset = items[::7]  # deterministic slice across categories
    results = run_comparison(items=subset, seed=42)
    assert set(results) == set(STRATEGIES)
    for result in results.values():
        metrics = result.metrics()
        assert metrics["requests"] == len(subset)
        assert 0.0 <= metrics["quality_pass_rate"] <= 1.0
        assert metrics["cost_per_1k_requests_usd"] >= 0
        assert metrics["p95_latency_ms"] >= metrics["p50_latency_ms"] >= 0
        assert 0.0 <= metrics["escalation_rate"] <= 1.0
        assert 0.0 <= metrics["failure_rate"] <= 1.0
    # Only the cascade escalates.
    assert results["always_cheap"].metrics()["escalation_rate"] == 0.0
    assert results["always_frontier"].metrics()["escalation_rate"] == 0.0


def test_runner_is_reproducible_with_same_seed() -> None:
    subset = items[::11]
    first = run_comparison(items=subset, seed=123)
    second = run_comparison(items=subset, seed=123)
    for strategy in STRATEGIES:
        assert first[strategy].metrics() == second[strategy].metrics()


def test_results_carry_version_size_date_and_synthetic_label(tmp_path) -> None:
    subset = items[::13]
    results = run_comparison(items=subset, seed=42)
    summary = write_results(results, subset, out_dir=tmp_path, seed=42)
    assert summary["dataset_version"] == "golden-v1"
    assert summary["dataset_size"] == len(subset)
    assert summary["date"]
    assert "synthetic" in summary["kind"]
    md_files = list(tmp_path.glob("*-synthetic-mock.md"))
    json_files = list(tmp_path.glob("*-synthetic-mock.json"))
    assert len(md_files) == len(json_files) == 1
    md = md_files[0].read_text()
    assert "SYNTHETIC" in md
    assert "golden-v1" in md
    assert "spot-check" in md
    chart = tmp_path / "pareto-synthetic.svg"
    assert chart.exists() and chart.stat().st_size > 0
    saved = json.loads(json_files[0].read_text())
    assert saved["dataset_version"] == "golden-v1"
