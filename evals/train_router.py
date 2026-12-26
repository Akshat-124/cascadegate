"""Train the learned router on eval outcomes (#15).

Labels come from eval outcomes: for each golden-dataset item, the
label is the cheapest tier whose (synthetic) answer passed scoring.
TF-IDF + logistic regression baseline, stratified held-out split,
shadow comparison against the rules router on held-out prompts, and a
versioned JSON artifact for pure-Python serving
(app/learned_router.py).

Outcomes are synthetic (evals/synthetic.py): the learned router learns
the synthetic quality model, so results are labelled synthetic and the
gateway default stays on the rules router behind a feature flag
(ROUTER_MODE=learned|shadow) until real provider outcomes exist.

    python -m evals.train_router
"""

from __future__ import annotations

import asyncio
import json
from collections import Counter
from datetime import date
from decimal import Decimal
from pathlib import Path

from app.accounting import UsageLedger
from app.policy import load_policy
from app.providers import CompletionRequest, ProviderError, ProviderMessage
from app.router import RulesRouter
from evals.dataset import DatasetItem, load_dataset, load_meta
from evals.scoring import score_answer
from evals.synthetic import SyntheticProvider

ARTIFACT_PATH = Path(__file__).with_name("artifacts") / "learned_router-v1.json"
RESULTS_PATH = Path(__file__).with_name("results") / "learned-router-comparison.md"
ARTIFACT_VERSION = "learned-router-v1"
TIERS = ("cheap", "mid", "frontier")


def tier_outcomes(
    items: list[DatasetItem], seed: int = 42
) -> dict[str, dict[str, bool]]:
    """item_id -> {tier: passed} from synthetic eval outcomes."""
    items_by_prompt = {item.prompt: item for item in items}
    outcomes: dict[str, dict[str, bool]] = {item.id: {} for item in items}
    for tier in TIERS:
        provider = SyntheticProvider(tier, items_by_prompt, seed=seed)
        for item in items:
            request = CompletionRequest(
                model=provider.model,
                messages=[ProviderMessage(role="user", content=item.prompt)],
            )
            try:
                result = asyncio.run(provider.complete(request))
                outcomes[item.id][tier] = score_answer(item, result.text)
            except ProviderError:
                outcomes[item.id][tier] = False
    return outcomes


def cheapest_passing_label(outcome: dict[str, bool]) -> str:
    for tier in TIERS:
        if outcome.get(tier):
            return tier
    return "frontier"  # nothing passed: strongest tier is the label


def stratified_split(
    items: list[DatasetItem], seed: int = 42, test_fraction: float = 0.3
) -> tuple[list[DatasetItem], list[DatasetItem]]:
    """Deterministic stratified split by category+difficulty."""
    import random

    rng = random.Random(seed)
    groups: dict[tuple[str, str], list[DatasetItem]] = {}
    for item in items:
        groups.setdefault((item.category, item.difficulty), []).append(item)
    train, test = [], []
    for group in groups.values():
        shuffled = sorted(group, key=lambda i: i.id)
        rng.shuffle(shuffled)
        cut = max(1, round(len(shuffled) * (1 - test_fraction)))
        train.extend(shuffled[:cut])
        test.extend(shuffled[cut:])
    return train, test


def train_pipeline(prompts: list[str], labels: list[str]):
    from sklearn.feature_extraction.text import TfidfVectorizer
    from sklearn.linear_model import LogisticRegression
    from sklearn.pipeline import Pipeline

    pipeline = Pipeline(
        [
            (
                "tfidf",
                TfidfVectorizer(
                    ngram_range=(1, 2), sublinear_tf=True, max_features=800
                ),
            ),
            ("logreg", LogisticRegression(max_iter=1000, alpha=0.25)),
        ]
    )
    pipeline.fit(prompts, labels)
    return pipeline


def export_artifact(pipeline, meta: dict, seed: int) -> dict:
    vectorizer = pipeline.named_steps["tfidf"]
    logreg = pipeline.named_steps["logreg"]
    return {
        "version": ARTIFACT_VERSION,
        "trained": date.today().isoformat(),
        "dataset_version": meta["version"],
        "dataset_size": meta["size"],
        "seed": seed,
        "kind": "synthetic outcomes — learned router trained on synthetic "
        "provider results, not real model behaviour",
        "classes": list(logreg.classes_),
        "vocabulary": {term: int(i) for term, i in vectorizer.vocabulary_.items()},
        "idf": [round(float(v), 6) for v in vectorizer.idf_],
        "coef": [[round(float(v), 6) for v in row] for row in logreg.coef_],
        "intercept": [round(float(v), 6) for v in logreg.intercept_],
    }


def evaluate_choices(
    items: list[DatasetItem],
    choices: dict[str, str],
    outcomes: dict[str, dict[str, bool]],
    labels: dict[str, str],
) -> dict:
    """Accuracy vs cheapest-passing label + simulated quality/cost."""
    policy = load_policy(None)
    ledger = UsageLedger(policy)
    from app.providers import TokenUsage

    n = len(items)
    correct = sum(1 for i in items if choices[i.id] == labels[i.id])
    passed = sum(1 for i in items if outcomes[i.id][choices[i.id]])
    total_cost = Decimal(0)
    for item in items:
        usage = TokenUsage(
            prompt_tokens=max(1, len(item.prompt.split())), completion_tokens=20
        )
        total_cost += ledger.price(choices[item.id], usage)
    return {
        "items": n,
        "label_accuracy": correct / n if n else 0.0,
        "quality_pass_rate": passed / n if n else 0.0,
        "cost_per_1k_requests_usd": float(total_cost) / n * 1000 if n else 0.0,
        "tier_distribution": dict(sorted(Counter(choices.values()).items())),
    }


def main() -> None:
    seed = 42
    items = load_dataset()
    meta = load_meta()
    outcomes = tier_outcomes(items, seed=seed)
    labels = {item.id: cheapest_passing_label(outcomes[item.id]) for item in items}
    train_items, test_items = stratified_split(items, seed=seed)
    pipeline = train_pipeline(
        [i.prompt for i in train_items], [labels[i.id] for i in train_items]
    )

    policy = load_policy(None)
    rules = RulesRouter(policy)
    learned_choices = {
        item.id: str(pipeline.predict([item.prompt])[0]) for item in test_items
    }
    # Same risk guardrail the served learned router applies.
    for item in test_items:
        decision = rules.decide([ProviderMessage(role="user", content=item.prompt)])
        if decision.features.risk_flags:
            learned_choices[item.id] = "frontier"
    rules_choices = {
        item.id: rules.decide(
            [ProviderMessage(role="user", content=item.prompt)]
        ).tier
        for item in test_items
    }
    learned_metrics = evaluate_choices(test_items, learned_choices, outcomes, labels)
    rules_metrics = evaluate_choices(test_items, rules_choices, outcomes, labels)

    ARTIFACT_PATH.parent.mkdir(parents=True, exist_ok=True)
    ARTIFACT_PATH.write_text(
        json.dumps(export_artifact(pipeline, meta, seed)) + "\n", encoding="utf-8"
    )

    learned_wins = (
        learned_metrics["quality_pass_rate"] >= rules_metrics["quality_pass_rate"]
        and learned_metrics["cost_per_1k_requests_usd"]
        <= rules_metrics["cost_per_1k_requests_usd"]
    )
    verdict = (
        "Learned router matches/beats rules on held-out synthetic outcomes, "
        "but outcomes are synthetic, so the gateway default stays on rules "
        "with the learned router behind ROUTER_MODE=learned|shadow until "
        "real provider outcomes exist."
        if learned_wins
        else "Learned router does not beat the rules router on held-out "
        "synthetic outcomes, so the gateway default stays on rules; the "
        "learned router ships behind ROUTER_MODE=learned|shadow for "
        "shadow comparison."
    )
    lines = [
        "# Learned router vs rules router — SYNTHETIC outcomes",
        "",
        f"- Dataset: `{meta['version']}`, {meta['size']} items · "
        f"Date: {date.today().isoformat()} · Seed: {seed}",
        f"- Split: {len(train_items)} train / {len(test_items)} held-out "
        "(stratified by category+difficulty; evaluation on held-out only)",
        "- Labels: cheapest tier whose synthetic answer passed scoring",
        "- Model: TF-IDF (1-2 grams, sublinear) + logistic regression; "
        f"artifact `{ARTIFACT_VERSION}` in evals/artifacts/",
        "- Pricing: policy file's dated example pricing",
        "",
        "> Synthetic outcomes: the learned router learned the synthetic "
        "quality model, not real model behaviour. Numbers below compare "
        "routing policies inside that synthetic world only.",
        "",
        "| Router | Label accuracy | Quality pass rate | Cost / 1K (USD) | Tiers |",
        "|---|---|---|---|---|",
        f"| rules (v1) | {rules_metrics['label_accuracy']:.3f} | "
        f"{rules_metrics['quality_pass_rate']:.3f} | "
        f"{rules_metrics['cost_per_1k_requests_usd']:.4f} | "
        f"{rules_metrics['tier_distribution']} |",
        f"| learned (v2) | {learned_metrics['label_accuracy']:.3f} | "
        f"{learned_metrics['quality_pass_rate']:.3f} | "
        f"{learned_metrics['cost_per_1k_requests_usd']:.4f} | "
        f"{learned_metrics['tier_distribution']} |",
        "",
        f"**Verdict:** {verdict}",
        "",
    ]
    RESULTS_PATH.parent.mkdir(parents=True, exist_ok=True)
    RESULTS_PATH.write_text("\n".join(lines), encoding="utf-8")
    print("\n".join(lines))


if __name__ == "__main__":
    main()
