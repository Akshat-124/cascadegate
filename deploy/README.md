# Deploy

Today: `docker compose up --build` from the repository root (app + Redis).

## Observability assets (#16)

- `grafana/cascadegate-dashboard.json` — import into Grafana, select a
  Prometheus datasource that scrapes the gateway's `/metrics`.
- `prometheus/alerts.yml` — alert rule examples (error-budget burn,
  breaker open, escalation spike, p95 latency). Tune before production.

Example Prometheus scrape config:

```yaml
scrape_configs:
  - job_name: cascadegate
    static_configs:
      - targets: ["localhost:8000"]
```

## Helm + k6 (#17)

- `helm/cascadegate/` — chart with probes, resource limits, HPA
  (CPU/memory; request-rate behind a flag), policy ConfigMap, and
  provider keys via `existingSecret` only.
- `k6/load-test.js` — constant-arrival-rate load test against mock
  providers; recorded local results in
  `k6/results-2026-12-26-local-mock.md` (environment-labelled).
