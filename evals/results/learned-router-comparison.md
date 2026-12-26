# Learned router vs rules router — SYNTHETIC outcomes

- Dataset: `golden-v1`, 204 items · Date: 2026-12-26 · Seed: 42
- Split: 143 train / 61 held-out (stratified by category+difficulty; evaluation on held-out only)
- Labels: cheapest tier whose synthetic answer passed scoring
- Model: TF-IDF (1-2 grams, sublinear) + logistic regression; artifact `learned-router-v1` in evals/artifacts/
- Pricing: policy file's dated example pricing

> Synthetic outcomes: the learned router learned the synthetic quality model, not real model behaviour. Numbers below compare routing policies inside that synthetic world only.

| Router | Label accuracy | Quality pass rate | Cost / 1K (USD) | Tiers |
|---|---|---|---|---|
| rules (v1) | 0.525 | 0.770 | 0.0218 | {'cheap': 39, 'frontier': 2, 'mid': 20} |
| learned (v2) | 0.656 | 0.705 | 0.0092 | {'cheap': 57, 'frontier': 2, 'mid': 2} |

**Verdict:** Learned router does not beat the rules router on held-out synthetic outcomes, so the gateway default stays on rules; the learned router ships behind ROUTER_MODE=learned|shadow for shadow comparison.
