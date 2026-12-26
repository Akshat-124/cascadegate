# Cache threshold sweep — SYNTHETIC paraphrases on golden dataset

- Dataset: `golden-v1`, 204 items · Date: 2026-12-26
- Pairs: 204 positive (prompt vs synthetic paraphrase), 198 negative (different prompts, same category)
- Embedder: local signed hashing embedding (app/cache.py)

| Threshold | Precision | Recall | F1 | False hits | Missed hits |
|---|---|---|---|---|---|
| 0.50 | 0.711 | 1.000 | 0.831 | 83 | 0 |
| 0.55 | 0.756 | 1.000 | 0.861 | 66 | 0 |
| 0.60 | 0.779 | 1.000 | 0.876 | 58 | 0 |
| 0.65 | 0.791 | 1.000 | 0.883 | 54 | 0 |
| 0.70 | 0.791 | 1.000 | 0.883 | 54 | 0 |
| 0.75 | 0.788 | 0.985 | 0.876 | 54 | 3 |
| 0.80 | 0.781 | 0.946 | 0.856 | 54 | 11 |
| 0.85 | 0.856 | 0.814 | 0.834 | 28 | 38 |
| 0.90 ← chosen | 0.973 | 0.716 | 0.825 | 4 | 58 |
| 0.95 | 1.000 | 0.299 | 0.460 | 0 | 143 |

Chosen threshold: **0.90** — best F1 among thresholds with precision >= 0.95, because a wrong cache hit (serving another question's answer) costs more than a miss. This value is set as `cache.similarity_threshold` in app/policy.yaml. Paraphrases are synthetic transforms; re-run this sweep when the embedder or dataset changes.
