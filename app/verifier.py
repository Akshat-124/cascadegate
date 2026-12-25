"""Deterministic answer verification.

The cascade (#9) is only safe if cheap answers are checked by rules,
not by model self-confidence. This verifier runs fast, deterministic
checks — non-empty, refusal detection, JSON parse + schema match,
length bounds, required format — and returns pass/fail with
machine-readable failure codes the cascade can act on.

No model calls, no network: overhead is microseconds, far under the
10 ms budget.
"""

from __future__ import annotations

import json
import re
from dataclasses import dataclass, field
from typing import Any, Literal

FailureCode = Literal[
    "empty_answer",
    "refusal_detected",
    "invalid_json",
    "schema_mismatch",
    "too_short",
    "too_long",
    "format_mismatch",
    "missing_required_content",
]

_REFUSAL_PATTERNS = re.compile(
    r"\b(i (?:can(?:not|'t)|am unable to|won't) (?:help|assist|provide|answer|comply)|"
    r"i'?m sorry,? but i|as an ai(?: language model)?,? i (?:can(?:not|'t)|am unable)|"
    r"i must decline|against my (?:policy|guidelines))\b",
    re.IGNORECASE,
)
_NUMBER_PATTERN = re.compile(r"^-?\d+(?:\.\d+)?$")
_LIST_LINE = re.compile(r"^\s*(?:[-*•]|\d+[.)])\s+\S", re.MULTILINE)


@dataclass(frozen=True)
class CheckResult:
    name: str
    passed: bool
    code: FailureCode | None = None


@dataclass(frozen=True)
class VerificationResult:
    passed: bool
    checks: tuple[CheckResult, ...] = field(default_factory=tuple)

    @property
    def failures(self) -> tuple[str, ...]:
        return tuple(c.code for c in self.checks if not c.passed and c.code)


def _type_matches(value: Any, expected: str) -> bool:
    return {
        "object": isinstance(value, dict),
        "array": isinstance(value, list),
        "string": isinstance(value, str),
        "number": isinstance(value, (int, float)) and not isinstance(value, bool),
        "integer": isinstance(value, int) and not isinstance(value, bool),
        "boolean": isinstance(value, bool),
        "null": value is None,
    }.get(expected, False)


def _schema_matches(value: Any, schema: dict) -> bool:
    """Minimal JSON-schema subset: type, required, properties, items."""
    expected_type = schema.get("type")
    if expected_type and not _type_matches(value, expected_type):
        return False
    if isinstance(value, dict):
        for key in schema.get("required", []):
            if key not in value:
                return False
        for key, subschema in schema.get("properties", {}).items():
            if key in value and not _schema_matches(value[key], subschema):
                return False
    if isinstance(value, list) and "items" in schema:
        return all(_schema_matches(item, schema["items"]) for item in value)
    return True


def verify_answer(
    text: str,
    *,
    requires_json: bool = False,
    json_schema: dict | None = None,
    min_chars: int = 1,
    max_chars: int = 20_000,
    required_format: Literal["json", "list", "number"] | None = None,
    must_contain: list[str] | None = None,
) -> VerificationResult:
    """Run all applicable deterministic checks against one answer."""
    checks: list[CheckResult] = []
    stripped = text.strip()

    checks.append(
        CheckResult("non_empty", bool(stripped), None if stripped else "empty_answer")
    )
    refused = bool(_REFUSAL_PATTERNS.search(stripped))
    checks.append(
        CheckResult("no_refusal", not refused, "refusal_detected" if refused else None)
    )
    too_short = 0 < len(stripped) < min_chars
    checks.append(
        CheckResult("min_length", not too_short, "too_short" if too_short else None)
    )
    too_long = len(stripped) > max_chars
    checks.append(
        CheckResult("max_length", not too_long, "too_long" if too_long else None)
    )

    if requires_json or required_format == "json" or json_schema is not None:
        parsed: Any = None
        valid_json = True
        try:
            parsed = json.loads(stripped)
        except (ValueError, TypeError):
            valid_json = False
        checks.append(
            CheckResult(
                "json_parse", valid_json, None if valid_json else "invalid_json"
            )
        )
        if valid_json and json_schema is not None:
            matches = _schema_matches(parsed, json_schema)
            checks.append(
                CheckResult(
                    "json_schema",
                    matches,
                    None if matches else "schema_mismatch",
                )
            )

    if required_format == "number":
        ok = bool(_NUMBER_PATTERN.match(stripped))
        checks.append(
            CheckResult("format_number", ok, None if ok else "format_mismatch")
        )
    elif required_format == "list":
        ok = len(_LIST_LINE.findall(stripped)) >= 2
        checks.append(
            CheckResult("format_list", ok, None if ok else "format_mismatch")
        )

    if must_contain:
        missing = [needle for needle in must_contain if needle not in text]
        checks.append(
            CheckResult(
                "required_content",
                not missing,
                "missing_required_content" if missing else None,
            )
        )

    return VerificationResult(
        passed=all(check.passed for check in checks),
        checks=tuple(checks),
    )
