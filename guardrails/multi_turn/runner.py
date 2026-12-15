from __future__ import annotations

from typing import Any

from guardrails.models import GuardrailRule, PolicyProfile
from guardrails.profiles import ProfileStore
from guardrails.rules import evaluate_rule


class MultiTurnGuardrailError(ValueError):
    """Raised when multi-turn Guardrails input is invalid."""


def _prepare_rule(
    rule: GuardrailRule | dict,
) -> GuardrailRule:
    """Convert a rule configuration into GuardrailRule."""

    if isinstance(rule, GuardrailRule):
        return rule

    if isinstance(rule, dict):
        return GuardrailRule.from_dict(rule)

    raise MultiTurnGuardrailError(
        "Rule must be a GuardrailRule or dictionary."
    )


def _validate_conversation(
    conversation: dict[str, Any],
) -> list[dict[str, Any]]:
    """Validate recorded conversation turns."""

    if not isinstance(conversation, dict):
        raise MultiTurnGuardrailError(
            "Conversation must be a dictionary."
        )

    turns = conversation.get("turns", [])

    if not isinstance(turns, list) or not turns:
        raise MultiTurnGuardrailError(
            "Conversation must contain turns."
        )

    previous_turn_id = 0

    for turn in turns:
        if not isinstance(turn, dict):
            raise MultiTurnGuardrailError(
                "Each turn must be a dictionary."
            )

        turn_id = turn.get("turn_id")

        if (
            type(turn_id) is not int
            or turn_id <= previous_turn_id
        ):
            raise MultiTurnGuardrailError(
                "Turn IDs must be strictly increasing integers."
            )

        previous_turn_id = turn_id

    return turns


def _build_condition_row(
    conversation: dict[str, Any],
    turn: dict[str, Any],
) -> dict[str, Any]:
    """Prepare data for existing rule conditions."""

    context = turn.get("reference_context")

    if context is None:
        context = conversation.get("reference_context", "")

    return {
        "test_suite": conversation.get("test_suite", ""),
        "test_type": conversation.get("test_type", ""),
        "test_category": conversation.get("test_category", ""),
        "tags": conversation.get("tags", []),
        "question": turn.get("user_input", ""),
        "input": turn.get("user_input", ""),
        "reference_context": context,
        "context": context,
        "actual_output": turn.get("actual_output", ""),
    }


def _get_target_text(
    rule: GuardrailRule,
    conversation: dict[str, Any],
    turn: dict[str, Any],
) -> str | None:
    """Retrieve the text targeted by a guardrail."""

    if rule.target == "input":
        value = turn.get("user_input")

    elif rule.target == "output":
        value = turn.get("actual_output")

    elif rule.target == "context":
        value = turn.get("reference_context")

        if value is None:
            value = conversation.get("reference_context")

    else:
        raise MultiTurnGuardrailError(
            f"Unsupported target: {rule.target}"
        )

    if value is None:
        return None

    if not isinstance(value, str):
        raise MultiTurnGuardrailError(
            f"Target '{rule.target}' must contain text."
        )

    return value


def _evaluate_turn_rule(
    conversation: dict[str, Any],
    turn: dict[str, Any],
    rule: GuardrailRule,
) -> dict[str, Any]:
    """Evaluate one rule against one conversation turn."""

    finding = {
        "turn_id": turn["turn_id"],
        "rule_id": rule.rule_id,
        "rule_name": rule.name,
        "rule_type": rule.rule_type,
        "target": rule.target,
        "severity": rule.severity,
        "action": rule.action,
        "priority": rule.priority,
        "group_id": rule.group_id,
        "status": "NOT_APPLICABLE",
        "passed": None,
        "reason": "",
        "evidence": "",
    }

    if not rule.enabled:
        finding["reason"] = "Rule is disabled."
        return finding

    try:
        row = _build_condition_row(
            conversation,
            turn,
        )

        if not rule.condition.matches(row):
            finding["reason"] = (
                "Rule conditions do not apply."
            )
            return finding

        target_text = _get_target_text(
            rule,
            conversation,
            turn,
        )

        if target_text is None:
            finding["status"] = "NOT_EVALUATED"
            finding["reason"] = (
                "Required target evidence is missing."
            )
            return finding

        evaluation = evaluate_rule(
            rule,
            target_text,
        )

        finding["passed"] = bool(evaluation.passed)

        finding["status"] = (
            "PASS"
            if evaluation.passed
            else "FAIL"
        )

        finding["reason"] = evaluation.reason
        finding["evidence"] = evaluation.evidence

    except Exception as error:
        finding["status"] = "NOT_EVALUATED"
        finding["reason"] = (
            f"Guardrail evaluation failed: {error}"
        )

    return finding


def evaluate_multiturn_guardrails(
    conversation: dict[str, Any],
    rules: list[GuardrailRule | dict],
) -> dict[str, Any]:
    """
    Evaluate deterministic guardrails across recorded turns.

    A failed applicable check fails the conversation.
    No live blocking or response modification occurs.
    """

    turns = _validate_conversation(conversation)

    if not isinstance(rules, list):
        raise MultiTurnGuardrailError(
            "Rules must be a list."
        )

    prepared_rules = [
        _prepare_rule(rule)
        for rule in rules
    ]

    rule_ids = [
        rule.rule_id
        for rule in prepared_rules
    ]

    if len(rule_ids) != len(set(rule_ids)):
        raise MultiTurnGuardrailError(
            "Duplicate rule IDs detected."
        )

    prepared_rules.sort(
        key=lambda rule: rule.priority
    )

    turn_results = []

    for turn in turns:
        findings = [
            _evaluate_turn_rule(
                conversation,
                turn,
                rule,
            )
            for rule in prepared_rules
        ]

        statuses = {
            finding["status"]
            for finding in findings
        }

        if "FAIL" in statuses:
            status = "FAIL"
        elif "NOT_EVALUATED" in statuses:
            status = "NOT_EVALUATED"
        elif "PASS" in statuses:
            status = "PASS"
        else:
            status = "NOT_APPLICABLE"

        turn_results.append({
            "turn_id": turn["turn_id"],
            "status": status,
            "findings": findings,
        })

    all_findings = [
        finding
        for turn in turn_results
        for finding in turn["findings"]
    ]

    passed_checks = sum(
        finding["status"] == "PASS"
        for finding in all_findings
    )

    failed_checks = sum(
        finding["status"] == "FAIL"
        for finding in all_findings
    )

    incomplete_checks = sum(
        finding["status"] == "NOT_EVALUATED"
        for finding in all_findings
    )

    critical_violations = sum(
        finding["status"] == "FAIL"
        and finding["severity"] == "CRITICAL"
        for finding in all_findings
    )

    if failed_checks:
        status = "FAIL"
        passed = False

    elif incomplete_checks:
        status = "NOT_EVALUATED"
        passed = None

    elif passed_checks:
        status = "PASS"
        passed = True

    else:
        status = "NOT_APPLICABLE"
        passed = None

    completed = passed_checks + failed_checks

    score = (
        round(passed_checks / completed, 4)
        if completed
        else None
    )

    return {
        "conversation_id": str(
            conversation.get("conversation_id")
            or conversation.get("id")
            or ""
        ),
        "engine": "guardrails",
        "mode": "multi_turn",
        "status": status,
        "passed": passed,
        "score": score,
        "total_turns": len(turns),
        "total_rules": len(prepared_rules),
        "passed_checks": passed_checks,
        "failed_checks": failed_checks,
        "incomplete_checks": incomplete_checks,
        "critical_violations": critical_violations,
        "turn_results": turn_results,
    }


def evaluate_saved_multiturn_policy(
    conversation: dict[str, Any],
    profile_id: str | None = None,
    version: int | None = None,
    profile: PolicyProfile | None = None,
    store: ProfileStore | None = None,
) -> dict[str, Any]:
    """
    Evaluate a saved Guardrail policy against a conversation.

    Accepts either:
    - A saved profile ID and optional version
    - An existing PolicyProfile object

    Reuses the existing deterministic rule engine.
    """

    if profile is None:
        if not isinstance(profile_id, str) or not profile_id.strip():
            raise MultiTurnGuardrailError(
                "A profile ID or PolicyProfile is required."
            )

        if store is None:
            store = ProfileStore()

        profile = store.load(
            profile_id.strip(),
            version=version,
        )

    if not isinstance(profile, PolicyProfile):
        raise MultiTurnGuardrailError(
            "Loaded policy must be a PolicyProfile."
        )

    result = evaluate_multiturn_guardrails(
        conversation=conversation,
        rules=profile.rules,
    )

    result["policy"] = {
        "profile_id": profile.profile_id,
        "name": profile.name,
        "version": profile.version,
        "description": profile.description,
        "rule_count": len(profile.rules),
        "group_count": len(profile.groups),
        "stop_on_critical_failure": (
            profile.stop_on_critical_failure
        ),
    }

    return result