# k6 load test results — 2026-12-26 (local, mock providers)

Environment (labelled, per issue #17 acceptance criteria):

- **Providers: mock** (deterministic, free). These numbers measure
  gateway overhead only — routing, verification, cache, accounting —
  not real provider latency or quality.
- Single uvicorn worker on a local dev VM (Python 3.12), in-memory
  semantic cache, rules router, rotating load-test tenants (the
  default policy rate-limits one tenant to 60 req/min).
- k6 v0.55.0, `constant-arrival-rate` at **20 RPS for 30s**, mixed
  prompts (simple QA, explanation, JSON-required, creative).

| Metric | Value |
|---|---|
| Requests | 601 |
| Throughput | 20.03 req/s |
| Error rate | 0.00% |
| Checks passed | 100% (status 200 + attempt trace header) |
| Latency p50 | 2.31 ms |
| Latency p95 | 2.81 ms |
| Latency avg / max | 2.35 ms / 15.14 ms |

Reproduce:

```bash
uvicorn app.main:app --host 127.0.0.1 --port 8000
BASE_URL=http://127.0.0.1:8000 RPS=20 DURATION=30s k6 run deploy/k6/load-test.js
```

Not yet measured: load behaviour on a Kubernetes cluster (kind/helm
install) and with real providers — do not quote these numbers as
production capacity.
