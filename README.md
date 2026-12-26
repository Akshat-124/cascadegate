# CascadeGate

**SLO-aware LLM routing gateway** — routes each request to the cheapest model
that can meet a quality, latency, and cost SLO, and proves the trade-off with
evals instead of vibes.

> Status: early development. Scaffold and the OpenAI-compatible API surface
> are in place; routing, verification, and evals land issue by issue. See the
> [issue tracker](https://github.com/Akshat-124/cascadegate/issues) and the
> [epic](https://github.com/Akshat-124/cascadegate/issues/20) for the roadmap.
> No performance or cost results are claimed until the eval harness measures them.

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

Try the OpenAI-compatible endpoint (served by the deterministic mock
provider until the HTTP adapter and router land):

```bash
curl -i http://127.0.0.1:8000/v1/chat/completions \
  -H "Content-Type: application/json" \
  -d '{"model":"cascadegate/auto","messages":[{"role":"user","content":"Say hello."}]}'
```

Every response carries an `X-Request-Id` header; errors use the standard
OpenAI error envelope. Existing OpenAI SDK clients work by changing only
`base_url` to `http://127.0.0.1:8000/v1`.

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
to serve through the policy's default tier using the OpenAI-compatible
HTTP adapter, which works with OpenAI, Groq, OpenRouter, Ollama, vLLM, or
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

## Roadmap

Tracked in GitHub issues: OpenAI-compatible API → routing policy → provider
adapters → rules router → cost accounting → verifier → cascade escalation →
golden-dataset evals → semantic cache → resilience → learned router →
observability → Helm/k6 → demo. MCP tools are a later backlog item.
