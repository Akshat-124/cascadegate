"""Golden dataset validation in CI (#11): schema, balance, versioning."""

from evals.build_dataset import DATASET_VERSION, build_items
from evals.dataset import balance_report, load_dataset, load_meta

items = load_dataset()
meta = load_meta()


def test_dataset_size_is_about_200() -> None:
    assert 180 <= len(items) <= 220


def test_categories_balanced() -> None:
    report = balance_report(items)
    assert set(report["by_category"]) == {
        "simple_qa",
        "summarization",
        "json_extraction",
        "coding",
        "math_reasoning",
        "support_replies",
    }
    assert all(count >= 25 for count in report["by_category"].values())


def test_difficulty_balanced() -> None:
    report = balance_report(items)
    assert set(report["by_difficulty"]) == {"easy", "medium", "hard"}
    assert all(count >= 40 for count in report["by_difficulty"].values())


def test_ids_and_prompts_unique() -> None:
    assert len({item.id for item in items}) == len(items)
    assert len({item.prompt for item in items}) == len(items)


def test_every_item_has_rubric_and_expectation() -> None:
    for item in items:
        assert item.rubric.strip()
        assert item.prompt.strip()
        if item.expected.type == "contains":
            assert item.expected.must_contain
        elif item.expected.type == "numeric":
            assert item.expected.value is not None
        elif item.expected.type == "json":
            assert item.expected.required_keys
            assert set(item.expected.values) <= set(item.expected.required_keys)
        elif item.expected.type == "rubric":
            assert item.expected.criteria and item.expected.keywords


def test_meta_matches_dataset() -> None:
    report = balance_report(items)
    assert meta["version"] == DATASET_VERSION
    assert meta["size"] == report["size"]
    assert meta["by_category"] == report["by_category"]
    assert meta["by_difficulty"] == report["by_difficulty"]
    assert meta["created"]


def test_dataset_matches_builder() -> None:
    # The committed JSONL must be exactly what the builder produces, so
    # hand-edits without a version bump cannot slip in.
    built = build_items()
    assert [item.model_dump() for item in built] == [
        item.model_dump() for item in items
    ]
