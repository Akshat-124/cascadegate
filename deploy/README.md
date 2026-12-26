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

Later issues add the Helm chart, HPA, and k6 load test (issue #17).
