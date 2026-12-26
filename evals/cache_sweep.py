"""Cache similarity-threshold sweep on golden dataset prompts (#13).

The threshold in policy.yaml must come from data, not a guess. This
sweep builds labelled prompt pairs from golden-v1:

- Positive pairs: a prompt and a deterministic paraphrase of itself
  (case/punctuation/filler-word changes) — a cache hit is correct.
- Negative pairs: two different prompts from the same category — a
  cache hit would serve the wrong answer (the poisoning case).

For each candidate threshold it reports precision/recall/F1 of the
hit decision and picks the threshold with the best F1 among those
with precision >= 0.95 (wrong hits cost more than misses).

Paraphrases are synthetic transforms of dataset prompts; the sweep is
labelled synthetic and the chosen threshold is conservative for the
local hashing embedding. Re-run when the embedder changes:

    python -m evals.cache_sweep
"""

from __future__ import annotations

import re
from datetime import date
from pathlib import Path

from app.cache import cosine, embed
from evals.dataset import load_dataset, load_meta

RESULTS_PATH = Path(__file__).with_name("results") / "cache-threshold-sweep.md"
_FILLER = re.compile(r"\b(please|kindly|just|actually)\b", re.IGNORECASE)


def paraphrase(prompt: str) -> str:
    """Deterministic light paraphrase: filler, case, punctuation."""
    text = _FILLER.sub("", prompt)
    text = text.replace("?", "").replace(".", " ").strip()
    text = re.sub(r"\s+", " ", text)
    return f"Please tell me: {text[0].lower()}{text[1:]}" if text else prompt


def build_pairs() -> tuple[list[float], list[float]]:
    items = load_dataset()
    embeddings = {item.id: embed(item.prompt) for item in items}
    positives = [
        cosine(embeddings[item.id], embed(paraphrase(item.prompt))) for item in items
    ]
    negatives = []
    by_category: dict[str, list] = {}
    for item in items:
        by_category.setdefault(item.category, []).append(item)
    for category_items in by_category.values():
        for first, second in zip(category_items, category_items[1:], strict=False):
            negatives.append(cosine(embeddings[first.id], embeddings[second.id]))
    return positives, negatives


def sweep(positives: list[float], negatives: list[float]) -> list[dict]:
    rows = []
    for step in range(50, 100, 5):
        threshold = step / 100
        tp = sum(1 for s in positives if s >= threshold)
        fp = sum(1 for s in negatives if s >= threshold)
        fn = len(positives) - tp
        precision = tp / (tp + fp) if tp + fp else 1.0
        recall = tp / len(positives) if positives else 0.0
        f1 = (
            2 * precision * recall / (precision + recall)
            if precision + recall
            else 0.0
        )
        rows.append(
            {
                "threshold": threshold,
                "precision": precision,
                "recall": recall,
                "f1": f1,
                "false_hits": fp,
                "missed_hits": fn,
            }
        )
    return rows


def choose_threshold(rows: list[dict]) -> dict:
    safe = [r for r in rows if r["precision"] >= 0.95]
    return max(safe or rows, key=lambda r: r["f1"])


def main() -> None:
    meta = load_meta()
    positives, negatives = build_pairs()
    rows = sweep(positives, negatives)
    chosen = choose_threshold(rows)
    lines = [
        "# Cache threshold sweep — SYNTHETIC paraphrases on golden dataset",
        "",
        f"- Dataset: `{meta['version']}`, {meta['size']} items · "
        f"Date: {date.today().isoformat()}",
        f"- Pairs: {len(positives)} positive (prompt vs synthetic "
        f"paraphrase), {len(negatives)} negative (different prompts, "
        "same category)",
        "- Embedder: local signed hashing embedding (app/cache.py)",
        "",
        "| Threshold | Precision | Recall | F1 | False hits | Missed hits |",
        "|---|---|---|---|---|---|",
    ]
    for row in rows:
        marker = " ← chosen" if row is chosen else ""
        lines.append(
            f"| {row['threshold']:.2f}{marker} | {row['precision']:.3f} | "
            f"{row['recall']:.3f} | {row['f1']:.3f} | {row['false_hits']} | "
            f"{row['missed_hits']} |"
        )
    lines += [
        "",
        f"Chosen threshold: **{chosen['threshold']:.2f}** — best F1 among "
        "thresholds with precision >= 0.95, because a wrong cache hit "
        "(serving another question's answer) costs more than a miss. "
        "This value is set as `cache.similarity_threshold` in "
        "app/policy.yaml. Paraphrases are synthetic transforms; re-run "
        "this sweep when the embedder or dataset changes.",
        "",
    ]
    RESULTS_PATH.parent.mkdir(parents=True, exist_ok=True)
    RESULTS_PATH.write_text("\n".join(lines), encoding="utf-8")
    print("\n".join(lines))


if __name__ == "__main__":
    main()
