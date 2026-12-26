"""Golden dataset schema and loader (#11).

The dataset is the fixed yardstick every cost/quality claim is measured
against, so items are schema-validated in CI and changes are reviewed
like code. Each item carries a category, a difficulty, the prompt, a
machine-checkable expectation, and a human-readable rubric.

Expectation types:
- ``contains``: answer must contain every ``must_contain`` string
  (case-insensitive) and none of ``must_not_contain``.
- ``numeric``: answer must contain a number within ``tolerance`` of
  ``value``.
- ``json``: answer must parse as JSON with ``required_keys`` present
  and every entry of ``values`` matching exactly.
- ``rubric``: open-ended answer scored against ``criteria`` by a judge
  or human; ``keywords`` are the deterministic proxy used by the
  synthetic/mock runner (#12) and are labelled as such wherever used.
"""

from __future__ import annotations

import json
from collections import Counter
from pathlib import Path
from typing import Literal

from pydantic import BaseModel, ConfigDict, Field, model_validator

Category = Literal[
    "simple_qa",
    "summarization",
    "json_extraction",
    "coding",
    "math_reasoning",
    "support_replies",
]
Difficulty = Literal["easy", "medium", "hard"]
ExpectedType = Literal["contains", "numeric", "json", "rubric"]

DATASET_PATH = Path(__file__).with_name("dataset.jsonl")
META_PATH = Path(__file__).with_name("dataset.meta.json")


class Expected(BaseModel):
    model_config = ConfigDict(extra="forbid")

    type: ExpectedType
    must_contain: list[str] = Field(default_factory=list)
    must_not_contain: list[str] = Field(default_factory=list)
    value: float | None = None
    tolerance: float = 0.01
    required_keys: list[str] = Field(default_factory=list)
    values: dict[str, str | int | float] = Field(default_factory=dict)
    criteria: list[str] = Field(default_factory=list)
    keywords: list[str] = Field(default_factory=list)

    @model_validator(mode="after")
    def check_type_fields(self) -> Expected:
        if self.type == "contains" and not self.must_contain:
            raise ValueError("contains expectation needs must_contain")
        if self.type == "numeric" and self.value is None:
            raise ValueError("numeric expectation needs value")
        if self.type == "json" and not self.required_keys:
            raise ValueError("json expectation needs required_keys")
        if self.type == "rubric" and not self.criteria:
            raise ValueError("rubric expectation needs criteria")
        if self.type == "rubric" and not self.keywords:
            raise ValueError("rubric expectation needs keywords (synthetic proxy)")
        return self


class DatasetItem(BaseModel):
    model_config = ConfigDict(extra="forbid")

    id: str = Field(min_length=1)
    category: Category
    difficulty: Difficulty
    prompt: str = Field(min_length=1)
    expected: Expected
    rubric: str = Field(min_length=1)
    # How the item was created: written out in full, or composed from a
    # reviewed template with curated seed values (see build_dataset.py).
    source: Literal["handwritten", "template"]


def load_dataset(path: Path | None = None) -> list[DatasetItem]:
    """Load and schema-validate the golden dataset."""
    dataset_path = path or DATASET_PATH
    items = []
    for line_number, line in enumerate(
        dataset_path.read_text(encoding="utf-8").splitlines(), start=1
    ):
        if not line.strip():
            continue
        try:
            items.append(DatasetItem.model_validate(json.loads(line)))
        except Exception as exc:
            raise ValueError(
                f"Invalid dataset item at {dataset_path}:{line_number}: {exc}"
            ) from exc
    ids = [item.id for item in items]
    if len(set(ids)) != len(ids):
        raise ValueError("Dataset contains duplicate item ids")
    return items


def load_meta(path: Path | None = None) -> dict:
    return json.loads((path or META_PATH).read_text(encoding="utf-8"))


def balance_report(items: list[DatasetItem]) -> dict:
    return {
        "size": len(items),
        "by_category": dict(sorted(Counter(i.category for i in items).items())),
        "by_difficulty": dict(sorted(Counter(i.difficulty for i in items).items())),
    }
