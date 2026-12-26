"""Deterministic scoring of answers against dataset expectations (#12).

Rubric items are scored by a keyword-coverage proxy here. That proxy is
only for synthetic/mock runs; a judge or human scores the rubric
criteria for real provider runs, with a spot-check sample in results.
"""

from __future__ import annotations

import json
import re

from evals.dataset import DatasetItem

_NUMBER = re.compile(r"-?\d+(?:\.\d+)?")
RUBRIC_KEYWORD_THRESHOLD = 0.6


def _contains(answer: str, needles: list[str]) -> bool:
    lowered = answer.lower()
    return all(needle.lower() in lowered for needle in needles)


def score_answer(item: DatasetItem, answer: str) -> bool:
    """True when the answer satisfies the item's expectation."""
    expected = item.expected
    if expected.must_not_contain and _contains(answer, expected.must_not_contain):
        return False
    if expected.type == "contains":
        return _contains(answer, expected.must_contain)
    if expected.type == "numeric":
        assert expected.value is not None
        return any(
            abs(float(found) - expected.value) <= expected.tolerance
            for found in _NUMBER.findall(answer)
        )
    if expected.type == "json":
        text = answer.strip()
        if text.startswith("```"):
            text = re.sub(r"^```(?:json)?\s*|\s*```$", "", text)
        try:
            parsed = json.loads(text)
        except ValueError:
            return False
        if not isinstance(parsed, dict):
            return False
        if any(key not in parsed for key in expected.required_keys):
            return False
        for key, value in expected.values.items():
            actual = parsed.get(key)
            if isinstance(value, (int, float)) and isinstance(actual, (int, float)):
                if abs(float(actual) - float(value)) > 1e-9:
                    return False
            elif str(actual).strip().lower() != str(value).strip().lower():
                return False
        return True
    if expected.type == "rubric":
        if not expected.keywords:
            return False
        lowered = answer.lower()
        covered = sum(1 for kw in expected.keywords if kw.lower() in lowered)
        return covered / len(expected.keywords) >= RUBRIC_KEYWORD_THRESHOLD
    return False
