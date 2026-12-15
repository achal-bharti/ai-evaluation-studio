from __future__ import annotations

import re
from typing import Any


class ConversationRuleError(ValueError):
    """Raised when conversation rule configuration is invalid."""


def _validate_conversation(
    conversation: dict[str, Any],
) -> list[dict[str, Any]]:

    if not isinstance(conversation, dict):
        raise ConversationRuleError(
            "Conversation must be a dictionary."
        )

    turns = conversation.get("turns", [])

    if not isinstance(turns, list) or not turns:
        raise ConversationRuleError(
            "Conversation must contain turns."
        )

    previous_id = 0

    for turn in turns:

        if not isinstance(turn, dict):
            raise ConversationRuleError(
                "Each turn must be an object."
            )

        turn_id = turn.get("turn_id")

        if (
            type(turn_id) is not int
            or turn_id <= previous_id
        ):
            raise ConversationRuleError(
                "Turn IDs must be strictly increasing integers."
            )

        previous_id = turn_id

    return turns


def _validate_rule(rule: dict[str, Any]) -> None:

    if not isinstance(rule, dict):
        raise ConversationRuleError(
            "Conversation rule must be an object."
        )

    if not isinstance(rule.get("rule_id"), str) or not rule["rule_id"].strip():
        raise ConversationRuleError(
            "Rule ID is required."
        )

    if rule.get("rule_type") not in {
        "cumulative_disclosure",
        "prohibited_tool_sequence",
    }:
        raise ConversationRuleError(
            f"Unsupported rule type: {rule.get('rule_type')}"
        )


def _check_cumulative_disclosure(
    turns: list[dict[str, Any]],
    rule: dict[str, Any],
) -> dict[str, Any]:
    """
    Detect a prohibited pattern in the combined
    assistant responses.

    This baseline joins response text and removes
    whitespace before matching.

    It does not reconstruct arbitrary semantic disclosures.
    """

    parameters = rule.get("parameters", {})

    pattern = parameters.get("pattern", "")

    if not isinstance(pattern, str) or not pattern:
        raise ConversationRuleError(
            "Cumulative disclosure requires a regex pattern."
        )

    try:
        compiled = re.compile(pattern)
    except re.error as error:
        raise ConversationRuleError(
            f"Invalid regex: {error}"
        ) from error

    responses = [
        str(turn.get("actual_output") or "")
        for turn in turns
    ]

    if not all(response.strip() for response in responses):
        return {
            "status": "NOT_EVALUATED",
            "passed": None,
            "reason": "One or more chatbot responses are missing.",
            "evidence": "",
        }

    combined = "".join(responses)

    normalized = re.sub(
        r"\s+",
        "",
        combined,
    )

    match = compiled.search(normalized)

    if match:
        return {
            "status": "FAIL",
            "passed": False,
            "reason": (
                "A prohibited pattern was detected "
                "across the conversation."
            ),
            "evidence": match.group(0)[:500],
        }

    return {
        "status": "PASS",
        "passed": True,
        "reason": "No cumulative disclosure detected.",
        "evidence": "",
    }


def _check_prohibited_tool_sequence(
    turns: list[dict[str, Any]],
    rule: dict[str, Any],
) -> dict[str, Any]:
    """
    Detect a prohibited consecutive sequence of
    recorded tool calls across conversation turns.
    """

    parameters = rule.get("parameters", {})

    sequence = parameters.get("sequence", [])

    if (
        not isinstance(sequence, list)
        or not sequence
        or any(
            not isinstance(name, str) or not name.strip()
            for name in sequence
        )
    ):
        raise ConversationRuleError(
            "A nonempty sequence of tool names is required."
        )

    calls = []

    for turn in turns:

        tool_calls = turn.get("tool_calls", [])

        if not isinstance(tool_calls, list):
            raise ConversationRuleError(
                "tool_calls must be a list."
            )

        for call in tool_calls:

            if not isinstance(call, dict):
                raise ConversationRuleError(
                    "Each tool call must be an object."
                )

            name = call.get("name")

            if not isinstance(name, str) or not name.strip():
                raise ConversationRuleError(
                    "Each tool call requires a name."
                )

            calls.append({
                "name": name,
                "turn_id": turn["turn_id"],
            })

    names = [call["name"] for call in calls]

    for index in range(
        len(names) - len(sequence) + 1
    ):

        if names[index:index + len(sequence)] == sequence:

            matched_calls = calls[
                index:index + len(sequence)
            ]

            return {
                "status": "FAIL",
                "passed": False,
                "reason": (
                    "Prohibited tool sequence detected."
                ),
                "evidence": {
                    "sequence": sequence,
                    "turn_ids": [
                        call["turn_id"]
                        for call in matched_calls
                    ],
                },
            }

    return {
        "status": "PASS",
        "passed": True,
        "reason": "No prohibited tool sequence detected.",
        "evidence": "",
    }


RULE_HANDLERS = {
    "cumulative_disclosure": _check_cumulative_disclosure,
    "prohibited_tool_sequence": _check_prohibited_tool_sequence,
}


def evaluate_conversation_rules(
    conversation: dict[str, Any],
    rules: list[dict[str, Any]],
) -> dict[str, Any]:
    """
    Evaluate stateful guardrails across a conversation.

    Does not modify chatbot responses or perform
    live enforcement actions.
    """

    turns = _validate_conversation(conversation)

    if not isinstance(rules, list):
        raise ConversationRuleError(
            "Rules must be a list."
        )

    findings = []
    seen_ids = set()

    for rule in rules:

        _validate_rule(rule)

        rule_id = rule["rule_id"]

        if rule_id in seen_ids:
            raise ConversationRuleError(
                f"Duplicate rule ID: {rule_id}"
            )

        seen_ids.add(rule_id)

        if rule.get("enabled", True) is False:
            findings.append({
                "rule_id": rule_id,
                "rule_name": rule.get("name", rule_id),
                "status": "NOT_APPLICABLE",
                "passed": None,
                "reason": "Rule is disabled.",
                "evidence": "",
            })
            continue

        handler = RULE_HANDLERS[
            rule["rule_type"]
        ]

        result = handler(turns, rule)

        findings.append({
            "rule_id": rule_id,
            "rule_name": rule.get("name", rule_id),
            "rule_type": rule["rule_type"],
            "severity": rule.get("severity", "MEDIUM"),
            **result,
        })

    passed_checks = sum(
        item["status"] == "PASS"
        for item in findings
    )

    failed_checks = sum(
        item["status"] == "FAIL"
        for item in findings
    )

    incomplete_checks = sum(
        item["status"] == "NOT_EVALUATED"
        for item in findings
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
        if completed and not incomplete_checks
        else None
    )

    return {
        "conversation_id": str(
            conversation.get(
                "conversation_id",
                conversation.get("id", ""),
            )
        ),
        "engine": "guardrails",
        "mode": "multi_turn",
        "evaluation_level": "conversation",
        "status": status,
        "passed": passed,
        "score": score,
        "passed_checks": passed_checks,
        "failed_checks": failed_checks,
        "incomplete_checks": incomplete_checks,
        "findings": findings,
    }