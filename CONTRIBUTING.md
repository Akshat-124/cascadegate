# Contributing to CascadeGate

## Workflow

- One issue = one branch = one PR.
- Branch names: `feat/<issue-number>-<short-slug>`, `fix/...`, `docs/...`, `eval/...`.
- Conventional commits: `feat(router): ...`, `test(cascade): ...`, `docs(readme): ...`.
- Every PR body links `Closes #<issue>` and includes what changed and how it was tested.

## Definition of done

- Code plus tests; `ruff check .` and `pytest -q` green locally and in CI.
- No secrets committed. Provider keys come from environment variables only.
- CI never calls paid APIs — mock providers only. Real-provider runs are manual
  and labelled with date and dataset size.
- Docs updated when behavior changes.
- New request paths emit metrics/logs (never raw prompt text by default).
- No cost or quality number is claimed in the README until the eval harness
  measures it.

## Local setup

```bash
python -m venv .venv
source .venv/bin/activate
pip install -e ".[dev]"
ruff check .
pytest -q
docker compose up --build   # app on :8000, Redis on :6379
```
