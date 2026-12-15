from __future__ import annotations

import math
from typing import Any


class ResultNormalizationError(ValueError):
    """Raised when an evaluation result is invalid."""


VALID_STATUSES = {
    "EVALUATED",
    "PARTIALLY_EVALUATED",
    "NOT_EVALUATED",
    "NOT_APPLICABLE",
}


STANDARD_FIELDS = {
    "conversation_id",
    "metric",
    "status",
    "score",
    "threshold",
    "passed",
    "reason",
    "turn_results",
}


def _validate_score(
    value: Any,
    field_name: str,
) -> float | None:
    """
    Validate a numerical score or threshold.
    """

    if value is None:
        return None

    if (
        isinstance(value, bool)
        or not isinstance(value, (int, float))
        or not math.isfinite(value)
        or not 0 <= value <= 1
    ):
        raise ResultNormalizationError(
            f"{field_name} must be between 0 and 1."
        )

    return round(float(value), 4)


def normalize_metric_result(
    result: dict[str, Any],
    scenario_id: str,
    metric_id: str,
    engine: str = "langsmith_local",
) -> dict[str, Any]:
    """
    Normalize a predefined or custom metric result.

    Preserves:
    - Evaluation status
    - Score
    - Threshold
    - PASS/FAIL
    - Turn-level results
    - Metric-specific findings

    Does not execute evaluations.
    """

    if not isinstance(result, dict):
        raise ResultNormalizationError(
            "Metric result must be a dictionary."
        )

    if not isinstance(scenario_id, str) or not scenario_id.strip():
        raise ResultNormalizationError(
            "Scenario ID is required."
        )

    if not isinstance(metric_id, str) or not metric_id.strip():
        raise ResultNormalizationError(
            "Metric ID is required."
        )

    status = result.get(
        "status",
        "NOT_EVALUATED",
    )

    if status not in VALID_STATUSES:
        raise ResultNormalizationError(
            f"Unsupported evaluation status: {status}"
        )

    score = _validate_score(
        result.get("score"),
        "Score",
    )

    threshold = _validate_score(
        result.get("threshold"),
        "Threshold",
    )

    passed = result.get("passed")

    if passed is not None and not isinstance(passed, bool):
        raise ResultNormalizationError(
            "Passed must be True, False, or None."
        )

    if status == "EVALUATED":

        if score is None:
            raise ResultNormalizationError(
                "Evaluated results require a score."
            )

        if passed is None:
            raise ResultNormalizationError(
                "Evaluated results require PASS/FAIL."
            )

    elif status in {
        "NOT_EVALUATED",
        "NOT_APPLICABLE",
    }:

        # Missing evidence or inapplicable metrics
        # must never be represented as a failure.
        score = None
        passed = None

    elif status == "PARTIALLY_EVALUATED":

        # Some turns could not be evaluated.
        # Preserve the available score, but do not
        # claim a definitive conversation-level PASS.
        passed = None

    turn_results = result.get(
        "turn_results",
        [],
    )

    if not isinstance(turn_results, list):
        raise ResultNormalizationError(
            "turn_results must be a list."
        )

    for turn in turn_results:
        if not isinstance(turn, dict):
            raise ResultNormalizationError(
                "Each turn result must be an object."
            )

    reason = result.get("reason", "")

    if not isinstance(reason, str):
        reason = str(reason)

    # Preserve metric-specific findings without
    # requiring dashboard-specific logic here.
    details = {
        key: value
        for key, value in result.items()
        if key not in STANDARD_FIELDS
    }

    return {
        "scenario_id": scenario_id.strip(),
        "conversation_id": str(
            result.get("conversation_id") or scenario_id
        ),
        "engine": engine,
        "metric_id": metric_id.strip(),
        "metric_name": str(
            result.get("metric") or metric_id
        ),
        "status": status,
        "score": score,
        "threshold": threshold,
        "passed": passed,
        "reason": reason,
        "turn_results": turn_results,
        "details": details,
    }


def normalize_metric_results(
    results: list[dict[str, Any]],
    scenario_id: str,
    engine: str = "langsmith_local",
) -> list[dict[str, Any]]:
    """
    Normalize multiple metric results
    belonging to one scenario.
    """

    if not isinstance(results, list):
        raise ResultNormalizationError(
            "Results must be a list."
        )

    normalized = []

    for result in results:

        if not isinstance(result, dict):
            raise ResultNormalizationError(
                "Each result must be a dictionary."
            )

        metric_id = result.get(
            "metric_id",
            result.get("metric"),
        )

        normalized.append(
            normalize_metric_result(
                result=result,
                scenario_id=scenario_id,
                metric_id=metric_id,
                engine=engine,
            )
        )

    return normalized