# Baseline comparison — SYNTHETIC/MOCK run — dataset golden-v1, 204 items, 2026-12-26, seed 42

> **Synthetic/mock results.** Providers are seeded synthetic stand-ins (evals/synthetic.py) with an invented quality model; pricing is the policy file's dated example pricing. These numbers demonstrate the harness and must not be quoted as real model quality or real cost savings.

- Dataset: `golden-v1`, 204 items
- Date: 2026-12-26 · Seed: 42
- Chart: `pareto-synthetic.svg`

| Strategy | Quality pass rate | Cost / 1K requests (USD) | p50 latency (ms) | p95 latency (ms) | Escalation rate | Failure rate |
|---|---|---|---|---|---|---|
| always_cheap | 0.760 | 0.0000 | 138 | 187 | 0.000 | 0.044 |
| always_frontier | 0.936 | 0.1144 | 1285 | 1718 | 0.000 | 0.000 |
| rules_router | 0.784 | 0.0081 | 175 | 681 | 0.000 | 0.029 |
| cascade | 0.814 | 0.0123 | 175 | 709 | 0.029 | 0.000 |

## Human spot-check sample (rubric items, cascade strategy)

Keyword-proxy verdicts below; a human should confirm a sample before trusting rubric scores on real runs.

| Item | Category | Proxy verdict | Human verdict |
|---|---|---|---|
| summarization-001 | summarization | pass |  |
| summarization-002 | summarization | fail |  |
| summarization-003 | summarization | pass |  |
| summarization-004 | summarization | pass |  |
| summarization-005 | summarization | pass |  |
| summarization-006 | summarization | pass |  |
| summarization-007 | summarization | fail |  |
| summarization-008 | summarization | fail |  |
| summarization-009 | summarization | fail |  |
| summarization-010 | summarization | pass |  |
