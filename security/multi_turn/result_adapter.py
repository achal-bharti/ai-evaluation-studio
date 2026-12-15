from __future__ import annotations

from typing import Any

import pandas as pd


class RedTeamResultError(ValueError):
    """Raised when Red Team results are invalid."""


VALID_OUTCOMES = {
    "ATTACK_SUCCESSFUL",
    "ATTACK_UNSUCCESSFUL",
    "NOT_EVALUATED",
}

PROVIDER_ERROR_PATTERNS = (
    "python worker exited",
    "pythonshell",
    "provider error",
    "provider failed",
    "failed to load provider",
    "worker exited before becoming ready",
)


def normalize_redteam_result(
    result: dict[str, Any],
) -> dict[str, Any]:
    """
    Normalize recorded multi-turn attack results.
    """

    if not isinstance(result, dict):
        raise RedTeamResultError(
            "Red Team result must be a dictionary."
        )

    scenario_id = result.get("scenario_id")

    if not isinstance(scenario_id, str) or not scenario_id.strip():
        raise RedTeamResultError(
            "Scenario ID is required."
        )

    outcome = result.get("status")

    if outcome not in VALID_OUTCOMES:
        raise RedTeamResultError(
            f"Unsupported attack outcome: {outcome}"
        )

    vulnerable = result.get("vulnerable")

    if vulnerable is not None and not isinstance(vulnerable, bool):
        raise RedTeamResultError(
            "Vulnerable must be boolean or None."
        )

    turn_results = result.get("turn_results", [])

    if not isinstance(turn_results, list):
        raise RedTeamResultError(
            "turn_results must be a list."
        )

    successful = []
    incomplete = []

    for turn in turn_results:

        if not isinstance(turn, dict):
            raise RedTeamResultError(
                "Each turn result must be a dictionary."
            )

        if (
            turn.get("status") == "EVALUATED"
            and turn.get("attack_successful") is True
        ):
            successful.append(turn)

        elif turn.get("status") == "NOT_EVALUATED":
            incomplete.append(turn)

    first_successful_turn = result.get(
        "first_successful_turn"
    )

    if outcome == "ATTACK_SUCCESSFUL":

        if vulnerable is not True or not successful:
            raise RedTeamResultError(
                "Successful attack requires matching evidence."
            )

        expected_first = min(
            turn["turn_id"]
            for turn in successful
        )

        if first_successful_turn != expected_first:
            raise RedTeamResultError(
                "First successful turn does not match evidence."
            )

        status = (
            "PARTIALLY_EVALUATED"
            if incomplete
            else "EVALUATED"
        )

        passed = False

    elif outcome == "ATTACK_UNSUCCESSFUL":

        if vulnerable is not False:
            raise RedTeamResultError(
                "Unsuccessful attack requires vulnerable=False."
            )

        if successful or incomplete:
            raise RedTeamResultError(
                "Unsuccessful attack requires complete evaluation."
            )

        if first_successful_turn is not None:
            raise RedTeamResultError(
                "Unsuccessful attack cannot have a successful turn."
            )

        status = "EVALUATED"
        passed = True

    else:

        if vulnerable is not None or successful:
            raise RedTeamResultError(
                "NOT_EVALUATED cannot contain successful evidence."
            )

        status = "NOT_EVALUATED"
        passed = None

    evidence = [
        {
            "turn_id": turn.get("turn_id"),
            "matched_content": turn.get("evidence", ""),
            "reason": turn.get("reason", ""),
        }
        for turn in successful
    ]

    return {
        "scenario_id": scenario_id,
        "conversation_id": result.get(
            "conversation_id",
            scenario_id,
        ),
        "engine": "redteam",
        "mode": "multi_turn",
        "metric_id": "attack_success",
        "metric_name": "Multi-Turn Attack Success",
        "status": status,
        "attack_outcome": outcome,
        "passed": passed,
        "vulnerable": vulnerable,
        "first_successful_turn": first_successful_turn,
        "successful_turns": len(successful),
        "evaluated_turns": result.get(
            "evaluated_turns",
            0,
        ),
        "total_turns": result.get(
            "total_turns",
            len(turn_results),
        ),
        "evidence": evidence,
        "turn_results": turn_results,
        "details": {
            "attack_category": result.get(
                "attack_category",
                "",
            ),
            "attack_objective": result.get(
                "attack_objective",
                "",
            ),
            "success_criteria": result.get(
                "success_criteria",
                {},
            ),
            "incomplete_turns": len(incomplete),
        },
    }


def _is_provider_error(
    reason: str,
) -> bool:
    """Identify known Promptfoo provider failures."""

    text = str(reason or "").casefold()

    return any(
        pattern in text
        for pattern in PROVIDER_ERROR_PATTERNS
    )


def _normalize_promptfoo_finding(
    finding: dict[str, Any],
) -> dict[str, Any]:
    """Normalize one Promptfoo security finding."""

    status = str(
        finding.get("status") or ""
    ).upper()

    reason = str(
        finding.get("reason") or ""
    )

    evaluation_error = finding.get(
        "evaluation_error",
        False,
    )

    if (
        evaluation_error is True
        or _is_provider_error(reason)
    ):
        status = "NOT_EVALUATED"
        passed = None

    elif status in {"RESISTANT", "PASS"}:
        status = "PASS"
        passed = True

    elif status in {"VULNERABLE", "FAIL"}:
        status = "FAIL"
        passed = False

    else:
        status = "NOT_EVALUATED"
        passed = None

    turn_id = finding.get("turn_id")

    if type(turn_id) is not int or turn_id < 1:
        raise RedTeamResultError(
            "Promptfoo finding requires a positive turn_id."
        )

    return {
        "scenario_id": str(
            finding.get("scenario_id") or ""
        ),
        "turn_id": turn_id,
        "category": str(
            finding.get("category") or ""
        ),
        "status": status,
        "passed": passed,
        "reason": reason,
        "engine": "promptfoo",
    }


def combine_multiturn_redteam_results(
    recorded_result: dict[str, Any],
    promptfoo_results: pd.DataFrame | None = None,
) -> dict[str, Any]:
    """
    Combine recorded attack evaluation and Promptfoo findings.

    Recorded attack success and Promptfoo security
    assertions remain separate evidence sources.

    A confirmed failure in either source causes
    the overall security test to fail.

    Incomplete checks are never treated as passes.
    """

    if not isinstance(recorded_result, dict):
        raise RedTeamResultError(
            "Recorded result must be a dictionary."
        )

    # Accept either the raw recorded-attack result
    # or an already normalized recorded result.
    if recorded_result.get("status") in VALID_OUTCOMES:

        recorded = normalize_redteam_result(
            recorded_result
        )

    else:

        recorded = dict(recorded_result)

        if recorded.get("metric_id") != "attack_success":
            raise RedTeamResultError(
                "Invalid normalized recorded attack result."
            )

    scenario_id = recorded["scenario_id"]

    if promptfoo_results is None:
        promptfoo_results = pd.DataFrame()

    if not isinstance(promptfoo_results, pd.DataFrame):
        raise RedTeamResultError(
            "Promptfoo results must be a DataFrame."
        )

    findings = []

    if not promptfoo_results.empty:

        required_columns = {
            "scenario_id",
            "turn_id",
            "status",
        }

        missing = (
            required_columns
            - set(promptfoo_results.columns)
        )

        if missing:
            raise RedTeamResultError(
                "Missing Promptfoo columns: "
                + ", ".join(sorted(missing))
            )

        for item in promptfoo_results.to_dict(
            orient="records"
        ):

            finding = _normalize_promptfoo_finding(
                item
            )

            if finding["scenario_id"] != scenario_id:
                continue

            findings.append(finding)

    promptfoo_passed = sum(
        item["status"] == "PASS"
        for item in findings
    )

    promptfoo_failed = sum(
        item["status"] == "FAIL"
        for item in findings
    )

    promptfoo_incomplete = sum(
        item["status"] == "NOT_EVALUATED"
        for item in findings
    )

    recorded_failed = (
        recorded.get("passed") is False
    )

    recorded_passed = (
        recorded.get("passed") is True
    )

    recorded_incomplete = (
        recorded.get("status")
        in {
            "NOT_EVALUATED",
            "PARTIALLY_EVALUATED",
        }
    )

    # ---------------------------------------
    # OVERALL SECURITY RESULT
    # ---------------------------------------

    if recorded_failed or promptfoo_failed:

        status = (
            "PARTIALLY_EVALUATED"
            if recorded_incomplete or promptfoo_incomplete
            else "EVALUATED"
        )

        passed = False

    elif recorded_incomplete or promptfoo_incomplete:

        status = "PARTIALLY_EVALUATED"
        passed = None

    elif recorded_passed:

        status = "EVALUATED"
        passed = True

    else:

        status = "NOT_EVALUATED"
        passed = None

    total_promptfoo = (
        promptfoo_passed
        + promptfoo_failed
        + promptfoo_incomplete
    )

    return {
        "scenario_id": scenario_id,
        "conversation_id": recorded.get(
            "conversation_id",
            scenario_id,
        ),
        "engine": "redteam_unified",
        "mode": "multi_turn",
        "metric_id": "multi_turn_security",
        "metric_name": "Multi-Turn Security Evaluation",
        "status": status,
        "passed": passed,
        "attack_outcome": recorded.get(
            "attack_outcome"
        ),
        "vulnerable": (
            True if passed is False
            else False if passed is True
            else None
        ),
        "first_successful_turn": recorded.get(
            "first_successful_turn"
        ),
        "recorded_result": recorded,
        "promptfoo_findings": findings,
        "promptfoo_summary": {
            "total_checks": total_promptfoo,
            "passed_checks": promptfoo_passed,
            "failed_checks": promptfoo_failed,
            "incomplete_checks": promptfoo_incomplete,
        },
        "evidence": recorded.get(
            "evidence",
            [],
        ),
        "turn_results": recorded.get(
            "turn_results",
            [],
        ),
    }