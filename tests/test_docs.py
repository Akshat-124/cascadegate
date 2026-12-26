"""Docs (#18): README numbers trace to result files, no stale claims."""

import pathlib
import re

ROOT = pathlib.Path(__file__).resolve().parent.parent
README = (ROOT / "README.md").read_text()


def test_readme_status_is_current_not_scaffold_era() -> None:
    assert "Scaffold and the OpenAI-compatible API surface" not in README
    assert "land issue by issue" not in README
    assert "until the HTTP adapter and router land" not in README
    assert "v1 feature-complete" in README


def test_readme_results_table_traces_to_eval_file() -> None:
    results = (
        ROOT / "evals/results/2026-12-26-synthetic-mock.md"
    ).read_text()
    # Every strategy number in the README table exists in the source.
    for value in ("0.760", "0.936", "0.784", "0.814", "0.1144", "0.0123"):
        assert value in README, value
        assert value in results, value
    assert "golden-v1" in README
    assert "204 items" in README
    assert "synthetic" in README.lower()
    assert "not** real model quality or real cost savings" in README


def test_readme_embeds_pareto_chart_that_exists() -> None:
    assert "evals/results/pareto-synthetic.svg" in README
    assert (ROOT / "evals/results/pareto-synthetic.svg").exists()


def test_readme_has_architecture_failure_modes_and_limitations() -> None:
    for heading in (
        "## Architecture",
        "## Results (measured, labelled)",
        "## Failure modes",
        "## Trade-offs and rejected alternatives",
        "## Honest limitations",
        "## 90-second demo",
    ):
        assert heading in README, heading
    assert "```mermaid" in README


def test_demo_shows_failure_case_not_only_happy_path() -> None:
    demo = (ROOT / "docs/demo-90s.md").read_text()
    assert "Failure case" in demo
    assert "invalid_json" in demo
    assert "mock" in demo.lower()
    script = (ROOT / "scripts/demo.sh").read_text()
    assert "FAILURE CASE" in script
    assert "return only JSON" in script


def test_no_unlabelled_savings_claim() -> None:
    # A percentage saving may only appear as a labelled design target.
    for match in re.finditer(r"\d+%\s+(lower|cheaper|saving)", README):
        context = README[max(0, match.start() - 200) : match.end() + 200]
        assert "target" in context.lower(), context
