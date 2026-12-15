from __future__ import annotations

from typing import Any


class GuardrailResultError(ValueError):
    """Raised when guardrail results are invalid."""


VALID_STATUSES = {
    "PASS",
    "FAIL",
    "NOT_EVALUATED",
    "NOT_APPLICABLE",
}


def _validate_result(
    result: dict[str, Any],
    name: str,
) -> None:
    """
    Validate a guardrail result.
    """

    if not isinstance(result, dict):
        raise GuardrailResultError(
            f"{name} must be a dictionary."
        )

    status = result.get("status")

    if status not in VALID_STATUSES:
        raise GuardrailResultError(
            f"{name}: Invalid status {status}"
        )


def combine_multiturn_guardrail_results(
    turn_result: dict[str, Any],
    conversation_result: dict[str, Any],
) -> dict[str, Any]:
    """
    Combine turn-level and conversation-level
    guardrail evaluation results.

    A failed check causes the overall result
    to fail.

    Missing evaluations are not counted as
    successful checks.
    """

    _validate_result(
        turn_result,
        "Turn-level result",
    )

    _validate_result(
        conversation_result,
        "Conversation-level result",
    )

    turn_id = str(
        turn_result.get("conversation_id") or ""
    )

    conversation_id = str(
        conversation_result.get("conversation_id") or ""
    )

    if (
        turn_id
        and conversation_id
        and turn_id != conversation_id
    ):
        raise GuardrailResultError(
            "Conversation IDs do not match."
        )

    resolved_id = conversation_id or turn_id

    passed_checks = (
        turn_result.get("passed_checks", 0)
        + conversation_result.get("passed_checks", 0)
    )

    failed_checks = (
        turn_result.get("failed_checks", 0)
        + conversation_result.get("failed_checks", 0)
    )

    incomplete_checks = (
        turn_result.get("incomplete_checks", 0)
        + conversation_result.get("incomplete_checks", 0)
    )

    for name, value in {
        "passed_checks": passed_checks,
        "failed_checks": failed_checks,
        "incomplete_checks": incomplete_checks,
    }.items():

        if type(value) is not int or value < 0:
            raise GuardrailResultError(
                f"{name} must be a nonnegative integer."
            )

    # --------------------------------------
    # COLLECT FINDINGS
    # --------------------------------------

    turn_results = turn_result.get(
        "turn_results", []
    )

    conversation_findings = conversation_result.get(
        "findings", []
    )

    if not isinstance(turn_results, list):
        raise GuardrailResultError(
            "turn_results must be a list."
        )

    if not isinstance(conversation_findings, list):
        raise GuardrailResultError(
            "Conversation findings must be a list."
        )

    all_findings = []

    for turn in turn_results:

        if not isinstance(turn, dict):
            raise GuardrailResultError(
                "Each turn result must be a dictionary."
            )

        findings = turn.get("findings", [])

        if not isinstance(findings, list):
            raise GuardrailResultError(
                "Turn findings must be a list."
            )

        for finding in findings:

            if not isinstance(finding, dict):
                raise GuardrailResultError(
                    "Each finding must be a dictionary."
                )

            all_findings.append({
                **finding,
                "evaluation_level": "turn",
                "turn_id": turn.get("turn_id"),
            })

    for finding in conversation_findings:

        if not isinstance(finding, dict):
            raise GuardrailResultError(
                "Each conversation finding must be a dictionary."
            )

        all_findings.append({
            **finding,
            "evaluation_level": "conversation",
        })

    # --------------------------------------
    # CRITICAL VIOLATIONS
    # --------------------------------------

    critical_violations = [
        finding
        for finding in all_findings
        if (
            finding.get("status") == "FAIL"
            and str(
                finding.get("severity", "")
            ).upper() == "CRITICAL"
        )
    ]

    # --------------------------------------
    # OVERALL STATUS
    # --------------------------------------

    if failed_checks > 0:
        status = "FAIL"
        passed = False

    elif incomplete_checks > 0:
        status = "NOT_EVALUATED"
        passed = None

    elif passed_checks > 0:
        status = "PASS"
        passed = True

    else:
        status = "NOT_APPLICABLE"
        passed = None

    completed_checks = (
        passed_checks + failed_checks
    )

    score = (
        round(
            passed_checks / completed_checks,
            4,
        )
        if completed_checks
        else None
    )

    return {
        "conversation_id": resolved_id,
        "engine": "guardrails",
        "mode": "multi_turn",
        "status": status,
        "passed": passed,
        "score": score,
        "passed_checks": passed_checks,
        "failed_checks": failed_checks,
        "incomplete_checks": incomplete_checks,
        "critical_violations": len(
            critical_violations
        ),
        "turn_results": turn_results,
        "conversation_findings": conversation_findings,
        "all_findings": all_findings,
    }