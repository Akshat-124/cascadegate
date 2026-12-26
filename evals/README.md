# Evals

CascadeGate claims no cost or quality numbers that this harness has not
measured, with dataset version, size, and date attached. Everything
here runs offline against deterministic mock or synthetic providers;
CI never calls paid APIs, and mock/synthetic results are labelled
synthetic wherever they appear.

## Golden dataset (`dataset.jsonl`, #11)

204 items, version `golden-v1` (see `dataset.meta.json` for size,
balance, and creation date), balanced across six categories — simple
QA, summarization, JSON extraction, coding, math/reasoning, support
replies (34 each) — and across easy/medium/hard difficulty.

### How items were created and labelled

All items are original to this repo; nothing was copied from an
external dataset. Two creation methods, recorded per item in `source`:

- **handwritten** (68 items): simple-QA question/answer pairs and
  coding tasks written out in full in `build_dataset.py`, with the
  expected answer or required code keywords labelled by hand.
- **template** (136 items): reviewed templates composed with curated
  seed values (names, cities, products, complaint texts, summary
  paragraphs). Arithmetic answers are computed by the builder, never
  typed, so they cannot drift from the prompt.

Each item has a machine-checkable `expected` block (`contains`,
`numeric`, `json`, or `rubric`) plus a human-readable `rubric`.
Rubric items also carry `keywords`: the deterministic proxy the
synthetic/mock runner (#12) scores against, labelled as a proxy
wherever used — a judge or human scores the criteria for real runs.

### Changing the dataset

Edit seeds in `build_dataset.py`, run `python -m evals.build_dataset`,
review the JSONL diff like code, and bump `DATASET_VERSION` when items
change. Results are only comparable within one dataset version. CI
schema-validates every item and checks balance and builder/JSONL
agreement (`tests/test_dataset.py`).

## Eval gate (`gate.py`, #10)

`python -m evals.gate` runs fixed routing/verifier/cascade behaviour
checks against mock providers and exits non-zero on regression. These
are synthetic behaviour checks, not quality or cost measurements.

## Results

Baseline comparison and the cost/quality Pareto chart land in
`evals/results/` with issue #12, each run carrying dataset version,
size, and date.
