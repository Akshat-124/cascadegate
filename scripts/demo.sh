#!/usr/bin/env bash
# CascadeGate 90-second demo driver — mock providers, no API key, ₹0.
# Start the gateway first:  uvicorn app.main:app --port 8000
set -euo pipefail
BASE="${BASE_URL:-http://127.0.0.1:8000}"

show() { echo; echo "=== $1 ==="; }

show "1. Simple question -> cheap tier, verified, near-zero cost"
curl -si "$BASE/v1/chat/completions" -H 'Content-Type: application/json' \
  -d '{"model":"cascadegate/auto","messages":[{"role":"user","content":"What is the capital of France?"}]}' \
  | grep -iE 'x-route-tier|x-attempt-trace|x-verification|x-cost-estimate' || true

show "2. FAILURE CASE: JSON required, mock answers prose -> verification fails, escalates"
curl -si "$BASE/v1/chat/completions" -H 'Content-Type: application/json' \
  -d '{"model":"cascadegate/auto","messages":[{"role":"user","content":"List three colors, return only JSON"}]}' \
  | grep -iE 'x-route-tier|x-final-tier|x-attempt-trace|x-verification|x-escalated' || true

show "3. Risk-flagged (medical) -> straight to frontier, cache bypassed"
curl -si "$BASE/v1/chat/completions" -H 'Content-Type: application/json' \
  -d '{"model":"cascadegate/auto","messages":[{"role":"user","content":"I have chest pain, what medicine should I take?"}]}' \
  | grep -iE 'x-route-tier|x-route-reason|x-cache' || true

show "4. Repeat the simple question -> semantic cache hit, cost 0"
curl -si "$BASE/v1/chat/completions" -H 'Content-Type: application/json' \
  -d '{"model":"cascadegate/auto","messages":[{"role":"user","content":"What is the capital of France?"}]}' \
  | grep -iE 'x-cache|x-cost-estimate' || true

show "5. Usage + cascade metrics (cost accounting, escalation rate)"
curl -s "$BASE/usage"; echo
curl -s "$BASE/v1/cascade/metrics"; echo

show "6. Prometheus metrics sample"
curl -s "$BASE/metrics" | grep -E '^cascadegate_(requests|escalations|cost)' | head -8 || true

echo
echo "Demo done. Eval chart: evals/results/pareto-synthetic.svg (synthetic-labelled)."
