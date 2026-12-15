from __future__ import annotations

from typing import Any, Callable

from evaluation.custom.metric_registry import (
    CustomMetricRegistry,
)

from evaluation.custom.single_turn_metric import (
    evaluate_single_turn_custom_metric,
)


class SingleTurnRunnerError(ValueError):
    """Raised when single-turn custom evaluation is invalid."""


def prepare_single_turn_case(
    test_case: dict[str, Any],
) -> dict[str, Any]:
    """
    Convert an existing single-turn test case
    into the format required by custom metrics.

    Supports both:
    - Existing tabular dataset rows
    - Normalized unified JSON scenarios
    """

    if not isinstance(test_case, dict):
        raise SingleTurnRunnerError(
            "Test case must be a dictionary."
        )

    test_id = str(
        test_case.get("id")
        or test_case.get("test_id")
        or ""
    )

    if test_case.get("mode") == "single_turn":

        turns = test_case.get("turns", [])

        if not isinstance(turns, list) or not turns:
            raise SingleTurnRunnerError(
                "Normalized single-turn scenario "
                "must contain one turn."
            )

        turn = turns[0]

        if not isinstance(turn, dict):
            raise SingleTurnRunnerError(
                "Turn must be a dictionary."
            )

        return {
            "id": test_id,
            "input": turn.get("user_input", ""),
            "actual_output": turn.get(
                "actual_output", ""
            ),
            "expected_output": turn.get(
                "expected_output", ""
            ),
            "reference_context": turn.get(
                "reference_context",
                test_case.get("reference_context", ""),
            ),
        }

    return {
        "id": test_id,

        "input": test_case.get(
            "input",
            test_case.get("question", ""),
        ),

        "actual_output": test_case.get(
            "actual_output", ""
        ),

        "expected_output": test_case.get(
            "expected_output", ""
        ),

        "reference_context": test_case.get(
            "reference_context", ""
        ),
    }


def run_single_turn_custom_metrics(
    test_cases: list[dict[str, Any]],
    metric_ids: list[str],
    judge_generate: Callable[[str], str],
    registry: CustomMetricRegistry | None = None,
) -> dict[str, Any]:
    """
    Execute selected custom single-turn metrics
    against one or more test cases.

    Uses:
    - Shared Custom Metric Registry
    - Existing custom single-turn evaluator
    - Provider-independent judge function

    Does not modify DeepEval or save results.
    """

    if not isinstance(test_cases, list) or not test_cases:
        raise SingleTurnRunnerError(
            "At least one test case is required."
        )

    if not isinstance(metric_ids, list) or not metric_ids:
        raise SingleTurnRunnerError(
            "At least one custom metric is required."
        )

    if not callable(judge_generate):
        raise SingleTurnRunnerError(
            "Judge generator must be callable."
        )

    if registry is None:
        registry = CustomMetricRegistry()

    metric_configs = registry.resolve_metrics(
        metric_ids=metric_ids,
        evaluation_mode="single_turn",
    )

    prepared_cases = [
        prepare_single_turn_case(case)
        for case in test_cases
    ]

    results = []

    for test_case in prepared_cases:

        for config in metric_configs:

            result = evaluate_single_turn_custom_metric(
                test_case=test_case,
                config=config,
                judge_generate=judge_generate,
            )

            results.append(result)

    evaluated = [
        result
        for result in results
        if result["status"] == "EVALUATED"
    ]

    passed_count = sum(
        result["passed"] is True
        for result in evaluated
    )

    failed_count = sum(
        result["passed"] is False
        for result in evaluated
    )

    not_evaluated_count = sum(
        result["status"] == "NOT_EVALUATED"
        for result in results
    )

    not_applicable_count = sum(
        result["status"] == "NOT_APPLICABLE"
        for result in results
    )

    if not_evaluated_count:
        status = (
            "PARTIALLY_COMPLETED"
            if evaluated
            else "NOT_EVALUATED"
        )
    else:
        status = "COMPLETED"

    return {
        "status": status,
        "evaluation_mode": "single_turn",
        "total_test_cases": len(prepared_cases),
        "total_metrics": len(metric_configs),
        "total_results": len(results),
        "passed_count": passed_count,
        "failed_count": failed_count,
        "not_evaluated_count": not_evaluated_count,
        "not_applicable_count": not_applicable_count,
        "results": results,
    }