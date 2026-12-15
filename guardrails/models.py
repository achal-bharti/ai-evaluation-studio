"""Typed policy models for parameterized, deterministic guardrails."""

from __future__ import annotations

from dataclasses import asdict, dataclass, field
from datetime import datetime, timezone
from typing import Any
import re
import uuid


RULE_TYPES = (
    "email_only",
    "pii",
    "secrets",
    "regex",
    "keywords",
    "json_schema",
    "length",
    "url_domain",
    "numeric",
    "exact_allowlist",
)
TARGETS = ("input", "output", "context")
SEVERITIES = ("LOW", "MEDIUM", "HIGH", "CRITICAL")
ACTIONS = ("flag", "block", "redact", "replace", "escalate")
GROUP_OPERATORS = ("ALL", "ANY")


def _now_iso() -> str:
    return datetime.now(timezone.utc).replace(microsecond=0).isoformat()


def _new_id(prefix: str) -> str:
    return f"{prefix}_{uuid.uuid4().hex[:10]}"


def _string_list(value: Any) -> list[str]:
    if value is None:
        return []
    if isinstance(value, str):
        value = re.split(r"[,|\n]", value)
    if not isinstance(value, (list, tuple, set)):
        value = [value]
    return [str(item).strip() for item in value if str(item).strip()]


def _normalized_tags(value: Any) -> set[str]:
    return {item.casefold() for item in _string_list(value)}


@dataclass(slots=True)
class RuleCondition:
    """Optional row filters. Empty fields match every row."""

    suites: list[str] = field(default_factory=list)
    test_types: list[str] = field(default_factory=list)
    categories: list[str] = field(default_factory=list)
    tags_any: list[str] = field(default_factory=list)
    input_contains: list[str] = field(default_factory=list)
    context_contains: list[str] = field(default_factory=list)
    negate: bool = False

    @classmethod
    def from_dict(cls, value: dict[str, Any] | None) -> "RuleCondition":
        value = value or {}
        return cls(
            suites=_string_list(value.get("suites", value.get("test_suite"))),
            test_types=_string_list(value.get("test_types", value.get("test_type"))),
            categories=_string_list(value.get("categories", value.get("test_category"))),
            tags_any=_string_list(value.get("tags_any", value.get("tags"))),
            input_contains=_string_list(value.get("input_contains")),
            context_contains=_string_list(value.get("context_contains")),
            negate=bool(value.get("negate", False)),
        )

    def matches(self, row: dict[str, Any]) -> bool:
        def equals_any(field: str, expected: list[str]) -> bool:
            if not expected:
                return True
            actual = str(row.get(field, "")).strip().casefold()
            return actual in {item.casefold() for item in expected}

        result = (
            equals_any("test_suite", self.suites)
            and equals_any("test_type", self.test_types)
            and equals_any("test_category", self.categories)
        )

        if result and self.tags_any:
            actual_tags = _normalized_tags(row.get("tags", ""))
            result = bool(actual_tags & {item.casefold() for item in self.tags_any})

        if result and self.input_contains:
            value = str(row.get("question", row.get("input", ""))).casefold()
            result = any(item.casefold() in value for item in self.input_contains)

        if result and self.context_contains:
            value = str(row.get("reference_context", row.get("context", ""))).casefold()
            result = any(item.casefold() in value for item in self.context_contains)

        return not result if self.negate else result


@dataclass(slots=True)
class GuardrailRule:
    name: str
    rule_type: str
    target: str = "output"
    parameters: dict[str, Any] = field(default_factory=dict)
    severity: str = "MEDIUM"
    action: str = "flag"
    condition: RuleCondition = field(default_factory=RuleCondition)
    group_id: str | None = None
    priority: int = 100
    enabled: bool = True
    rule_id: str = field(default_factory=lambda: _new_id("rule"))

    def __post_init__(self) -> None:
        self.rule_type = str(self.rule_type).strip().lower()
        self.target = str(self.target).strip().lower()
        self.severity = str(self.severity).strip().upper()
        self.action = str(self.action).strip().lower()
        if self.rule_type not in RULE_TYPES:
            raise ValueError(f"Unsupported rule type: {self.rule_type}")
        if self.target not in TARGETS:
            raise ValueError(f"Unsupported rule target: {self.target}")
        if self.severity not in SEVERITIES:
            raise ValueError(f"Unsupported severity: {self.severity}")
        if self.action not in ACTIONS:
            raise ValueError(f"Unsupported action: {self.action}")
        if not self.name.strip():
            raise ValueError("Rule name is required.")
        self.priority = int(self.priority)

    @classmethod
    def from_dict(cls, value: dict[str, Any]) -> "GuardrailRule":
        return cls(
            rule_id=str(value.get("rule_id") or value.get("id") or _new_id("rule")),
            name=str(value.get("name") or "Unnamed rule"),
            rule_type=str(value.get("rule_type") or value.get("type") or "regex"),
            target=str(value.get("target", "output")),
            parameters=dict(value.get("parameters") or {}),
            severity=str(value.get("severity", "MEDIUM")),
            action=str(value.get("action", "flag")),
            condition=RuleCondition.from_dict(value.get("condition")),
            group_id=(str(value["group_id"]) if value.get("group_id") else None),
            priority=int(value.get("priority", 100)),
            enabled=bool(value.get("enabled", True)),
        )

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass(slots=True)
class RuleGroup:
    name: str
    operator: str = "ALL"
    rule_ids: list[str] = field(default_factory=list)
    priority: int = 100
    enabled: bool = True
    group_id: str = field(default_factory=lambda: _new_id("group"))

    def __post_init__(self) -> None:
        self.operator = str(self.operator).strip().upper()
        if self.operator not in GROUP_OPERATORS:
            raise ValueError(f"Unsupported group operator: {self.operator}")
        if not self.name.strip():
            raise ValueError("Group name is required.")
        self.rule_ids = [str(item) for item in self.rule_ids]
        self.priority = int(self.priority)

    @classmethod
    def from_dict(cls, value: dict[str, Any]) -> "RuleGroup":
        return cls(
            group_id=str(value.get("group_id") or value.get("id") or _new_id("group")),
            name=str(value.get("name") or "Unnamed group"),
            operator=str(value.get("operator", "ALL")),
            rule_ids=_string_list(value.get("rule_ids")),
            priority=int(value.get("priority", 100)),
            enabled=bool(value.get("enabled", True)),
        )

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass(slots=True)
class PolicyProfile:
    name: str
    description: str = ""
    rules: list[GuardrailRule] = field(default_factory=list)
    groups: list[RuleGroup] = field(default_factory=list)
    stop_on_critical_failure: bool = False
    profile_id: str = field(default_factory=lambda: _new_id("policy"))
    version: int = 1
    created_at: str = field(default_factory=_now_iso)
    updated_at: str = field(default_factory=_now_iso)

    def __post_init__(self) -> None:
        if not self.name.strip():
            raise ValueError("Policy name is required.")
        self.version = max(1, int(self.version))
        rule_ids = [rule.rule_id for rule in self.rules]
        if len(rule_ids) != len(set(rule_ids)):
            raise ValueError("Rule IDs must be unique inside a policy.")
        known = set(rule_ids)
        for group in self.groups:
            missing = set(group.rule_ids) - known
            if missing:
                raise ValueError(
                    f"Group {group.name!r} references unknown rule IDs: {sorted(missing)}"
                )

    @classmethod
    def from_dict(cls, value: dict[str, Any]) -> "PolicyProfile":
        return cls(
            profile_id=str(value.get("profile_id") or value.get("id") or _new_id("policy")),
            name=str(value.get("name") or "Untitled policy"),
            description=str(value.get("description") or ""),
            version=int(value.get("version", 1)),
            rules=[GuardrailRule.from_dict(item) for item in value.get("rules", [])],
            groups=[RuleGroup.from_dict(item) for item in value.get("groups", [])],
            stop_on_critical_failure=bool(value.get("stop_on_critical_failure", False)),
            created_at=str(value.get("created_at") or _now_iso()),
            updated_at=str(value.get("updated_at") or _now_iso()),
        )

    def to_dict(self) -> dict[str, Any]:
        return {
            "profile_id": self.profile_id,
            "name": self.name,
            "description": self.description,
            "version": self.version,
            "stop_on_critical_failure": self.stop_on_critical_failure,
            "created_at": self.created_at,
            "updated_at": self.updated_at,
            "rules": [rule.to_dict() for rule in self.rules],
            "groups": [group.to_dict() for group in self.groups],
        }

    def validate(self) -> None:
        self.__post_init__()
