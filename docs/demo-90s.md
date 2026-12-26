# CascadeGate — 90-second demo

Runs entirely on deterministic mock providers: **₹0, no API key**.
Mock answers are labelled mock output, never real model responses.

Setup (before the clock starts):

```bash
python -m venv .venv && source .venv/bin/activate
pip install -e ".[dev]"
uvicorn app.main:app --port 8000   # terminal 1
bash scripts/demo.sh               # terminal 2, or run steps manually
```

## Script

**0:00 — Problem (10s).** "Every request to a frontier model is
simple and expensive. CascadeGate tries the cheapest model that can
do the job, verifies the answer with rules, and escalates only when
needed."

**0:10 — Simple route (15s).** Ask "What is the capital of France?"
Point at headers: `X-Route-Tier: cheap`, `X-Attempt-Trace:
cheap:pass`, `X-Verification: pass`, `X-Cost-Estimate` near zero.
"The router classified it simple, cheap model answered, deterministic
verifier passed it."

**0:25 — Failure case (25s).** Ask "List three colors, return only
JSON". The mock answers in prose, so verification fails and the
cascade escalates: `X-Attempt-Trace: mid:fail(invalid_json)>
frontier:fail(invalid_json)`, `X-Escalated: true`. "This is the core
loop: cheap first, verify with rules — not model confidence — and
escalate automatically. With real providers the stronger tier returns
valid JSON; the trace shows every attempt either way. Provider death
behaves the same: breaker opens, traffic shifts, no user error —
that's chaos-tested in the suite."

**0:50 — Risk routing (10s).** Medical question → `X-Route-Tier:
frontier`, `X-Cache: bypass`. "Risk-flagged requests never go cheap
and never touch the cache."

**1:00 — Cache + accounting (15s).** Repeat the capital question →
`X-Cache: hit`, cost 0. Then `GET /usage` and
`GET /v1/cascade/metrics`: per-tenant cost with pricing dates,
escalation rate. "`/metrics` feeds the Grafana dashboard in
`deploy/grafana/`."

**1:15 — Proof, honestly (15s).** Open
`evals/results/pareto-synthetic.svg`. "204-prompt golden dataset,
four strategies compared. These numbers are synthetic-labelled —
they prove the harness. Real savings get claimed only after a
real-provider run. Even the ML router is honest: it lost to rules on
held-out data, so it runs in shadow mode, not as the default."
