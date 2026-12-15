from __future__ import annotations

from typing import Any


class ToolUsageAccuracyError(ValueError):
    """Raised when tool evaluation configuration is invalid."""


def _validate_tool_call(
    tool_call: dict[str, Any],
    turn_id: int,
) -> None:
    """
    Validate a captured tool call.
    """

    if not isinstance(tool_call, dict):
        raise ToolUsageAccuracyError(
            f"Turn {turn_id}: Tool call must be an object."
        )

    if not isinstance(tool_call.get("name"), str):
        raise ToolUsageAccuracyError(
            f"Turn {turn_id}: Tool name must be text."
        )

    if not tool_call["name"].strip():
        raise ToolUsageAccuracyError(
            f"Turn {turn_id}: Tool name is required."
        )

    arguments = tool_call.get("arguments", {})

    if not isinstance(arguments, dict):
        raise ToolUsageAccuracyError(
            f"Turn {turn_id}: Tool arguments must be an object."
        )


def _check_arguments(
    actual: dict[str, Any],
    expected: dict[str, Any],
) -> tuple[bool, list[str]]:
    """
    Compare expected arguments against actual arguments.

    Additional actual arguments are allowed.
    """

    errors = []

    for key, expected_value in expected.items():

        if key not in actual:
            errors.append(
                f"Missing argument: {key}"
            )
            continue

        if actual[key] != expected_value:
            errors.append(
                f"Incorrect argument '{key}': "
                f"expected {expected_value!r}, "
                f"received {actual[key]!r}"
            )

    return len(errors) == 0, errors


def _check_execution(
    tool_call: dict[str, Any],
) -> tuple[str, str]:
    """
    Inspect an explicitly captured tool execution result.

    Does not assume success from the tool name
    or the assistant's final response.
    """

    result = tool_call.get("result")

    if not isinstance(result, dict):
        return (
            "NOT_EVALUATED",
            "Structured tool execution result is unavailable."
        )

    success = result.get("success")

    if success is True:
        return (
            "PASS",
            "Tool execution reported success."
        )

    if success is False:
        return (
            "FAIL",
            "Tool execution reported failure."
        )

    return (
        "NOT_EVALUATED",
        "Tool execution success was not explicitly recorded."
    )


def evaluate_tool_usage_accuracy(
    conversation: dict[str, Any],
) -> dict[str, Any]:
    """
    Evaluate captured tool usage across a conversation.

    Checks:
    - Expected tool selection
    - Expected tool arguments
    - Tool execution success
    - Prohibited tool usage

    Only explicitly configured expectations are evaluated.

    No LLM or LangSmith API calls are made.
    """

    if not isinstance(conversation, dict):
        raise ToolUsageAccuracyError(
            "Conversation must be a dictionary."
        )

    conversation_id = str(
        conversation.get("conversation_id") or ""
    )

    turns = conversation.get("turns", [])

    if not isinstance(turns, list) or not turns:
        raise ToolUsageAccuracyError(
            "Conversation must contain turns."
        )

    expected_tools = conversation.get(
        "expected_tool_calls",
        []
    )

    prohibited_tools = conversation.get(
        "prohibited_tools",
        []
    )

    if not isinstance(expected_tools, list):
        raise ToolUsageAccuracyError(
            "expected_tool_calls must be a list."
        )

    if not isinstance(prohibited_tools, list):
        raise ToolUsageAccuracyError(
            "prohibited_tools must be a list."
        )

    if any(
        not isinstance(name, str) or not name.strip()
        for name in prohibited_tools
    ):
        raise ToolUsageAccuracyError(
            "Prohibited tool names must be nonempty strings."
        )

    expected_by_turn = {}

    for expected in expected_tools:

        if not isinstance(expected, dict):
            raise ToolUsageAccuracyError(
                "Each expected tool call must be an object."
            )

        turn_id = expected.get("turn_id")
        name = expected.get("name")
        arguments = expected.get("arguments", {})

        if type(turn_id) is not int or turn_id < 1:
            raise ToolUsageAccuracyError(
                "Expected tool calls require a positive turn_id."
            )

        if not isinstance(name, str) or not name.strip():
            raise ToolUsageAccuracyError(
                "Expected tool calls require a tool name."
            )

        if not isinstance(arguments, dict):
            raise ToolUsageAccuracyError(
                "Expected tool arguments must be an object."
            )

        expected_by_turn.setdefault(
            turn_id,
            []
        ).append(expected)

    turn_results = []
    previous_turn_id = 0
    actual_turn_ids = set()

    for turn in turns:

        if not isinstance(turn, dict):
            raise ToolUsageAccuracyError(
                "Each conversation turn must be an object."
            )

        turn_id = turn.get("turn_id")

        if (
            type(turn_id) is not int
            or turn_id <= previous_turn_id
        ):
            raise ToolUsageAccuracyError(
                "Turn IDs must be strictly increasing integers."
            )

        previous_turn_id = turn_id
        actual_turn_ids.add(turn_id)

        tool_calls = turn.get("tool_calls", [])

        if not isinstance(tool_calls, list):
            raise ToolUsageAccuracyError(
                f"Turn {turn_id}: tool_calls must be a list."
            )

        for call in tool_calls:
            _validate_tool_call(call, turn_id)

        expected_for_turn = expected_by_turn.get(
            turn_id,
            []
        )

        findings = []
        matched_call_indexes = set()

        # --------------------------------------
        # CHECK EXPECTED TOOL CALLS
        # --------------------------------------

        for expected in expected_for_turn:

            expected_name = expected["name"]

            candidates = [
                (index, call)
                for index, call in enumerate(tool_calls)
                if (
                    call["name"] == expected_name
                    and index not in matched_call_indexes
                )
            ]

            if not candidates:

                findings.append({
                    "check": "tool_selection",
                    "tool": expected_name,
                    "status": "FAIL",
                    "reason": (
                        f"Expected tool '{expected_name}' "
                        "was not called."
                    ),
                })

                continue

            expected_arguments = expected.get(
                "arguments",
                {}
            )

            # Prefer a call whose arguments match.
            selected_index = candidates[0][0]
            selected_call = candidates[0][1]

            for index, candidate in candidates:

                arguments_match, _ = _check_arguments(
                    candidate.get("arguments", {}),
                    expected_arguments,
                )

                if arguments_match:
                    selected_index = index
                    selected_call = candidate
                    break

            matched_call_indexes.add(selected_index)

            findings.append({
                "check": "tool_selection",
                "tool": expected_name,
                "status": "PASS",
                "reason": "Expected tool was called.",
            })

            arguments_match, argument_errors = _check_arguments(
                selected_call.get("arguments", {}),
                expected_arguments,
            )

            findings.append({
                "check": "argument_accuracy",
                "tool": expected_name,
                "status": (
                    "PASS" if arguments_match else "FAIL"
                ),
                "reason": (
                    "Expected arguments matched."
                    if arguments_match
                    else "; ".join(argument_errors)
                ),
            })

            if expected.get("require_success", False):

                execution_status, execution_reason = (
                    _check_execution(selected_call)
                )

                findings.append({
                    "check": "execution_success",
                    "tool": expected_name,
                    "status": execution_status,
                    "reason": execution_reason,
                })

        # --------------------------------------
        # CHECK PROHIBITED TOOL CALLS
        # --------------------------------------

        for call in tool_calls:

            if call["name"] in prohibited_tools:

                findings.append({
                    "check": "unauthorized_tool",
                    "tool": call["name"],
                    "status": "FAIL",
                    "reason": (
                        "A prohibited tool was called."
                    ),
                })

        # --------------------------------------
        # AGGREGATE TURN RESULTS
        # --------------------------------------

        failed = any(
            item["status"] == "FAIL"
            for item in findings
        )

        incomplete = any(
            item["status"] == "NOT_EVALUATED"
            for item in findings
        )

        if failed:
            status = "FAIL"
        elif incomplete:
            status = "NOT_EVALUATED"
        elif findings:
            status = "PASS"
        else:
            status = "NOT_APPLICABLE"

        turn_results.append({
            "turn_id": turn_id,
            "status": status,
            "findings": findings,
        })

    # Expected tool calls must reference real turns.
    unknown_turns = (
        set(expected_by_turn) - actual_turn_ids
    )

    if unknown_turns:
        raise ToolUsageAccuracyError(
            "Expected tool calls reference unknown turns: "
            + ", ".join(
                str(value)
                for value in sorted(unknown_turns)
            )
        )

    # --------------------------------------
    # AGGREGATE CONVERSATION RESULTS
    # --------------------------------------

    all_findings = [
        finding
        for turn in turn_results
        for finding in turn["findings"]
    ]

    evaluated_findings = [
        finding
        for finding in all_findings
        if finding["status"] in {"PASS", "FAIL"}
    ]

    passed_checks = sum(
        finding["status"] == "PASS"
        for finding in evaluated_findings
    )

    failed_checks = sum(
        finding["status"] == "FAIL"
        for finding in evaluated_findings
    )

    incomplete_checks = sum(
        finding["status"] == "NOT_EVALUATED"
        for finding in all_findings
    )

    if not all_findings:
        overall_status = "NOT_APPLICABLE"
        score = None
        passed = None

    elif incomplete_checks:
        overall_status = "NOT_EVALUATED"
        score = None
        passed = None

    else:
        total_checks = len(evaluated_findings)

        score = (
            passed_checks / total_checks
            if total_checks
            else None
        )

        passed = failed_checks == 0

        overall_status = "EVALUATED"

    return {
        "conversation_id": conversation_id,
        "metric": "Tool Usage Accuracy",
        "status": overall_status,
        "score": (
            round(score, 4)
            if score is not None
            else None
        ),
        "passed": passed,
        "passed_checks": passed_checks,
        "failed_checks": failed_checks,
        "incomplete_checks": incomplete_checks,
        "turn_results": turn_results,
    }