# CascadeGate

**SLO-aware LLM routing gateway** — routes each request to the cheapest model
that can meet a quality, latency, and cost SLO, and proves the trade-off with
evals instead of vibes.

> Status: v1 feature-complete — routing, cascade escalation, semantic
> cache, resilience, observability, Helm/k6 deploy assets, and the eval
> harness are merged (see the
> [issue tracker](https://github.com/Akshat-124/cascadegate/issues) and
> [epic](https://github.com/Akshat-124/cascadegate/issues/20)). Default
> runs use deterministic mock providers; every published number below is
> labelled with its environment, and synthetic results are never quoted
> as real model quality or real savings.

## Why

Every product running LLMs in production pays three bills: model cost, latency,
and provider outages. Sending every request to a frontier model is simple and
expensive; sending everything to a cheap model is fast and sometimes wrong.
CascadeGate is the layer in between:

1. **Classify** the request (task type, complexity, risk, output format).
2. **Try cheap first** for simple, low-risk work.
3. **Verify** the answer with deterministic checks — never model self-confidence alone.
4. **Escalate** to a stronger model only when verification fails or risk is high.
5. **Cache** semantically similar, non-sensitive answers.
6. **Account** for every token, millisecond, and cent per request.

## Quickstart

With Docker (app + Redis):

```bash
docker compose up --build
curl http://127.0.0.1:8000/healthz
```

Local development:

```bash
python -m venv .venv
source .venv/bin/activate
pip install -e ".[dev]"
uvicorn app.main:app --reload
```

Try the OpenAI-compatible endpoint (deterministic mock providers by
default — free, no API key; response headers show the route decision,
verification verdict, attempt trace, and cost estimate):

```bash
curl -i http://127.0.0.1:8000/v1/chat/completions \
  -H "Content-Type: application/json" \
  -d '{"model":"cascadegate/auto","messages":[{"role":"user","content":"Say hello."}]}'
```

Every response carries an `X-Request-Id` header; errors use the standard
OpenAI error envelope. Existing OpenAI SDK clients work by changing only
`base_url` to `http://127.0.0.1:8000/v1`.

## Architecture

```mermaid
flowchart LR
    Client[OpenAI SDK client] --> GW[CascadeGate API]
    GW --> RL[Rate + budget limits]
    RL --> Router[Rules router<br/>risk / complexity / format]
    Router --> Cache{Semantic cache<br/>safe requests only}
    Cache -->|hit, cost 0| Client
    Cache -->|miss| Cascade[Cheap-first cascade]
    Cascade --> Cheap[Cheap tier]
    Cheap --> Verify{Deterministic<br/>verifier}
    Verify -->|pass| Client
    Verify -->|fail / provider error| Mid[Mid tier]
    Mid --> Verify2{Verifier}
    Verify2 -->|pass| Client
    Verify2 -->|fail| Frontier[Frontier tier]
    Frontier --> Client
    GW --> Ledger[Cost ledger<br/>/usage]
    GW --> Metrics[Prometheus /metrics<br/>OTel traces]
    Policy[policy.yaml<br/>tiers, dated pricing, SLOs] -.-> Router
    Policy -.-> Cascade
```

Each provider sits behind a circuit breaker with jittered retries;
an open breaker makes the cascade escalate instead of erroring.
Only verified answers enter the cache, and risk-flagged requests
bypass it entirely and route straight to frontier.

## Results (measured, labelled)

Baseline comparison on the golden dataset — **synthetic/mock run**:
seeded synthetic providers with an invented quality model and the
policy file's dated example pricing. These numbers demonstrate the
harness; they are **not** real model quality or real cost savings.
Source: [`evals/results/2026-12-26-synthetic-mock.md`](evals/results/2026-12-26-synthetic-mock.md)
(dataset `golden-v1`, 204 items, 2026-12-26, seed 42).

| Strategy | Quality pass rate | Cost / 1K requests (USD) | p95 latency (ms) | Escalation rate |
|---|---|---|---|---|
| always_cheap | 0.760 | 0.0000 | 187 | 0.000 |
| always_frontier | 0.936 | 0.1144 | 1718 | 0.000 |
| rules_router | 0.784 | 0.0081 | 681 | 0.000 |
| cascade | 0.814 | 0.0123 | 709 | 0.029 |

![Cost/quality Pareto chart (synthetic)](evals/results/pareto-synthetic.svg)

Other measured results, each with its environment:

| Result | Value | Environment / source |
|---|---|---|
| Learned router vs rules (held-out quality) | 0.705 vs 0.770 — learned did **not** replace rules | Synthetic outcomes, golden-v1 143/61 split, 2026-12-26 · [`evals/results/learned-router-comparison.md`](evals/results/learned-router-comparison.md) |
| Cache similarity threshold | 0.90 (precision 0.973, recall 0.716) | Synthetic paraphrases on golden-v1, 2026-12-26 · [`evals/results/cache-threshold-sweep.md`](evals/results/cache-threshold-sweep.md) |
| Gateway load test | 20 RPS × 30s, p50 2.31 ms, p95 2.81 ms, 0% errors | Local single uvicorn worker, mock providers, 2026-12-26 · [`deploy/k6/results-2026-12-26-local-mock.md`](deploy/k6/results-2026-12-26-local-mock.md) |
| Test suite | 159 tests, coverage gate ≥80% in CI | Mock providers only; CI never calls paid APIs |

Design targets (≥30% lower cost than always-frontier at ≤2 points
quality drop, p95 no worse than frontier) remain **targets to
measure with real providers**, not claims.

## 90-second demo

[`docs/demo-90s.md`](docs/demo-90s.md) is a timed script that runs
entirely on mock providers (₹0, no API key): simple route → JSON
verification failure with escalation trace → risk-flagged request
straight to frontier → usage/metrics → Pareto chart. It shows a
failure case, not only the happy path. Or just run it:

```bash
uvicorn app.main:app --port 8000   # terminal 1
bash scripts/demo.sh               # terminal 2
```

## Failure modes

| Failure | Behaviour |
|---|---|
| Cheap model returns malformed JSON / refusal / empty | Verifier fails it, cascade escalates; trace shows `cheap:fail(invalid_json)>mid:pass` |
| Provider timeout / 5xx | Jittered retries, then escalation; breaker opens after repeated failures and traffic shifts tier with no user-facing error (chaos-tested) |
| All tiers error | Clean typed error (504/502/400), never a stack trace |
| Tenant over rate/budget limit | Clean 429 with reason; cache hits stay free; never a silent downgrade |
| Redis (cache) unreachable | Cache degrades to in-memory/miss; never a user error |
| Invalid policy file | Startup fails fast with a clear `PolicyError` |
| Learned-router artifact missing/corrupt | Falls back to rules router |

## Trade-offs and rejected alternatives

- **Deterministic verifier over LLM-as-judge for escalation:**
  microsecond, free, reproducible checks (JSON/schema/format/refusal)
  decide escalation. An LLM judge costs tokens, adds latency, and can
  be wrong in correlated ways. Cost: semantic wrongness that passes
  format checks is not caught — the eval harness measures that gap.
- **Rules router as default, learned router flag-gated:** the learned
  router was measured on held-out data and lost to rules on quality,
  so it ships in shadow mode instead of being promoted on hope.
- **Local hashing embedding for the cache** instead of a hosted
  embedding API: ₹0, no prompt text leaves the process, deterministic
  in CI. Cost: weaker semantics than a real embedding model; the
  threshold sweep quantifies precision/recall for this embedder.
- **In-memory ledger/metrics by default:** zero-dependency local runs;
  the ledger interface is the seam for Redis counters when running
  multiple replicas (per-replica usage is a known limitation today).
- **No streaming yet:** explicitly rejected with a clear error rather
  than half-supported; cascade verification needs the full answer.

## Honest limitations

- No live paid-provider run has been measured yet; all quality/cost
  numbers are synthetic-labelled and pricing is dated example pricing.
- Usage ledger and cascade metrics are per-process; multi-replica
  totals need the Redis-backed ledger (not yet built).
- Helm chart is lint/template-verified; a kind-cluster install has
  not been run in the build environment.
- Grafana dashboard is JSON-validated, not imported into a live
  Grafana in the build environment.
- Cache embedding is a hashing embedder, not a semantic model.

## Routing policy

Model tiers (cheap/mid/frontier), provider endpoints, dated pricing, SLOs,
tenant budgets, and cache safety flags live in
[`app/policy.yaml`](app/policy.yaml) — reviewed config, never hardcoded in
Python. The app validates the policy at startup and fails fast with a clear
error if it is invalid. Point `POLICY_PATH` at another file to override it.
Provider keys are referenced by environment-variable name only
(`api_key_env`); secrets never live in the policy file. Pricing in the
shipped file is example pricing — replace it with your provider's current
numbers and update `as_of`. Inspect the effective policy at `GET /v1/policy`.

## Providers

By default the gateway serves through the deterministic mock provider
(`PROVIDER_MODE=mock`) — free and reproducible. Set `PROVIDER_MODE=http`
to serve each tier through its policy endpoint using the
OpenAI-compatible HTTP adapter, which works with OpenAI, Groq,
OpenRouter, Ollama, vLLM, or
anything speaking the same API. Endpoint and model come from
`app/policy.yaml`; the API key comes from the environment variable the
policy names (`api_key_env`). Switching providers is config only.

## Routing

Every request is classified by the rules router (token length, code/math/
reasoning signals, JSON requirement, PII/finance/medical/legal risk flags;
optional `X-Task-Type` hint header) and routed cheap/mid/frontier with a
fixed precedence: risk first, then hard reasoning, then technical tasks,
then simple QA. Every response explains itself via `X-Route-Tier`,
`X-Route-Model`, and `X-Route-Reason` headers — reasons never contain
prompt text.

## Cost accounting

Every request is priced from provider usage × the dated policy pricing
for its tier and returned in the `X-Cost-Estimate` header (USD). Totals
per tenant (`X-Tenant-Id` header, default `default`), tier, and model are
at `GET /usage` (alias `/v1/usage`), including the `pricing_as_of` date
for each tier so a cost number always says which price list produced it.
Cached requests cost 0; escalated requests cost the sum of all attempts.

## Verification

Cheap answers are checked by deterministic rules, not model
self-confidence: non-empty, refusal detection, JSON parse + schema match,
length bounds, and required format. Every response carries
`X-Verification: pass|fail` (plus `X-Verification-Failures` with
machine-readable codes on failure). The cascade escalates on failure.

## Cascade

Try cheap, verify, escalate only when needed: if deterministic
verification fails (or a provider errors), the request automatically
moves to the next tier, capped at 3 attempts. Responses carry
`X-Attempts`, `X-Escalated`, `X-Final-Tier`, and an `X-Attempt-Trace`
like `cheap:fail(invalid_json)>mid:pass`; cost accounting sums every
attempt. `GET /v1/cascade/metrics` reports requests, escalations, and
the escalation rate.

## Learned router (experimental, flag-gated)

A TF-IDF + logistic-regression router trained on eval outcomes
(label = cheapest tier that passed) ships behind a feature flag:
`ROUTER_MODE=rules` (default), `learned`, or `shadow` (rules decide,
learned prediction recorded in `X-Shadow-Route-Tier` and agreement
metrics at `GET /v1/router/metrics`). Training is offline
(`python -m evals.train_router`, scikit-learn); serving is pure
Python from the versioned artifact in `evals/artifacts/`, with the
same risk guardrail as rules (risk-flagged → frontier) and fallback
to rules if the artifact fails to load.

On held-out golden-dataset prompts with synthetic outcomes, the
learned router was cheaper but lower quality than rules, so it did
**not** replace the default — see
`evals/results/learned-router-comparison.md` (labelled synthetic;
the learned router learned the synthetic quality model, not real
model behaviour).

## Semantic cache

Similar, non-sensitive requests can be served from a semantic cache
(local deterministic hashing embedding, cosine similarity, per-task
TTL, tenant isolation; in-memory by default, Redis with
`CACHE_BACKEND=redis`). Responses carry `X-Cache: hit|miss|bypass`;
hits cost 0 and skip the cascade. `GET /v1/cache/metrics` reports the
hit rate. The similarity threshold in `app/policy.yaml` was chosen by
a sweep on golden-dataset prompts (`evals/cache_sweep.py`, results in
`evals/results/cache-threshold-sweep.md`), not guessed.

**Cache-poisoning risk and mitigations.** A wrong hit serves one
question's answer to a different question, and a cached bad answer
repeats its mistake for every similar request until TTL expiry.
Mitigations: risk-flagged (PII/finance/medical/legal) and
personalized/time-sensitive requests are never cached or served from
cache; only deterministically verified answers are stored; entries
are isolated per tenant; raw prompts are not stored (embedding +
answer + metadata only); the threshold is precision-first from the
sweep; per-task TTLs bound how long any entry can live; cache store
failures degrade to misses, never errors.

## Resilience

Providers go down; the gateway makes that boring. Each provider sits
behind a circuit breaker (closed → open → half-open, thresholds in
`app/policy.yaml`): while open, requests fail fast and the cascade
escalates to the next tier. Transient failures (timeouts, 5xx) retry
with jittered backoff; refusals and 4xx are never retried.
Per-tenant rate limits and monthly budget limits from policy return
clean 429s — a tenant over budget gets a clear error, never a silent
downgrade (cache hits stay free). Breaker states, retry counts, and
rate-limit rejections are at `GET /v1/resilience/metrics`.

## Observability

If it isn't on a dashboard, it didn't happen. `GET /metrics` exposes
Prometheus metrics: request rate by route/final tier, latency
histograms, estimated cost rate, tokens, provider attempts,
escalations, cache hit rate, verification failures by code, circuit
breaker state, and rate/budget rejections. No prompt text and no
tenant label on any metric — label values come from small fixed sets
only. A Grafana dashboard (cost/latency/quality panels) lives at
`deploy/grafana/cascadegate-dashboard.json` (import it and pick your
Prometheus datasource), and alert-rule examples including error-budget
burn are in `deploy/prometheus/alerts.yml`.

Every chat request also produces one OpenTelemetry trace:
`chat_completion` → cascade attempts → `provider.complete` + `verify`
per attempt, with tier/model/verdict/cost attributes and never any
prompt text. Export is opt-in: `OTEL_TRACES_EXPORTER=console` prints
spans to stdout; install an OTLP exporter package to ship traces to a
collector in production.

## Deploy (Helm + k6)

A Helm chart lives at `deploy/helm/cascadegate`: resource
requests/limits, liveness/readiness probes on `/healthz`, policy via
ConfigMap, provider keys only from an existing Secret
(`existingSecret` — never plaintext in values), optional in-chart
Redis, and an HPA (CPU/memory by default; request-rate metric behind
a flag for clusters with a custom-metrics adapter).

```bash
docker build -t cascadegate:0.1.0 .
helm install cascadegate deploy/helm/cascadegate
kubectl port-forward svc/cascadegate-cascadegate 8000:80
```

Load test with k6 against mock providers (free, deterministic):

```bash
BASE_URL=http://localhost:8000 RPS=20 DURATION=30s k6 run deploy/k6/load-test.js
```

Recorded local mock results (20 RPS, 30s, p95 2.81 ms, 0% errors,
labelled with environment) are in
`deploy/k6/results-2026-12-26-local-mock.md` — gateway overhead only,
not production capacity.

## Evals

Quality and cost claims are measured, not vibes: a versioned golden
dataset (`evals/dataset.jsonl`, 204 original items across simple QA,
summarization, JSON extraction, coding, math/reasoning, and support
replies, balanced by difficulty) with machine-checkable expectations
and rubrics, schema-validated in CI. See
[evals/README.md](evals/README.md) for how items were created and
labelled. The baseline runner (`python -m evals.runner`) compares
always-cheap, always-frontier, rules router, and cascade and writes a
cost/quality Pareto chart to `evals/results/`, every number carrying
dataset version, size, and date. Default runs use seeded synthetic
providers and are labelled synthetic/mock — they demonstrate the
harness, not real model quality or real savings.

## Testing and the eval gate

CI proves behaviour without spending API money: unit tests, end-to-end
integration scenarios through the HTTP API against scripted mock
providers (happy path, escalation, provider failure, risk routing —
zero external calls), and a deterministic eval gate
(`python -m evals.gate`) with fixed routing/verifier/cascade
expectations that fails the build on regression. Coverage of `app` +
`evals` is measured on every pytest run and the build fails below 80%;
see [docs/ci-coverage-artifact.md](docs/ci-coverage-artifact.md) for
the one workflow step that publishes the report as a CI artifact.

Run the checks CI runs:

```bash
ruff check .
pytest -q
python -m evals.gate
```

## Repository layout

```text
app/        FastAPI service (API, router, verifier, providers, cache)
tests/      Unit and integration tests (mock providers; CI never calls paid APIs)
evals/      Golden dataset and baseline comparison harness
deploy/     Helm chart, k6 load test, Grafana dashboard, Prometheus alerts
.github/    CI workflows and PR template
```

## Working agreement

One issue = one branch = one PR. Conventional commits. Every PR links its
issue (`Closes #N`), explains what changed, and shows how it was tested.
See [CONTRIBUTING.md](CONTRIBUTING.md).

## MCP server

Agents can check cost and routing before spending tokens. CascadeGate
exposes three **read-only** MCP tools over stdio —
`estimate_cost`, `explain_route`, and `get_usage` — wrapping the same
router, policy, cache rules, and ledger as the HTTP API:

```bash
python -m app.mcp_server          # or: cascadegate-mcp
# Match a running gateway's /usage numbers exactly:
CASCADEGATE_URL=http://localhost:8000 python -m app.mcp_server
```

Example MCP client config:

```json
{
  "mcpServers": {
    "cascadegate": {
      "command": "python",
      "args": ["-m", "app.mcp_server"],
      "env": {"CASCADEGATE_URL": "http://localhost:8000"}
    }
  }
}
```

Tools never call a provider and never read or write the cache, so
they cannot bypass tenant budget or no-cache rules: an over-budget
tenant gets `allowed: false` from `estimate_cost`, and
risk-flagged/personalized prompts report `cache: "bypass"` exactly
like the HTTP gateway.

## Roadmap

v1 scope (issues #1–#18) is merged: OpenAI-compatible API → routing
policy → provider adapters → rules router → cost accounting → verifier
→ cascade escalation → golden-dataset evals → semantic cache →
resilience → learned router → observability → Helm/k6 → docs/demo.
MCP tools (`estimate_cost`, `explain_route`, `get_usage`) shipped as
the backlog item. Next: real-provider eval runs to replace synthetic
numbers with measured ones.
