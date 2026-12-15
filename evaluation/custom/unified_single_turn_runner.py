from __future__ import annotations

import math
import statistics

from copy import deepcopy
from typing import Any, Callable

import pandas as pd

from core.run_store import RunStore, create_run_id

from evaluation.metrics.catalog import METRIC_CATALOG

from evaluation.unified_runner import (
    run_unified_deepeval,
)

from evaluation.custom.metric_registry import (
    CustomMetricRegistry,
)

from evaluation.custom.single_turn_runner import (
    prepare_single_turn_case,
)

from evaluation.custom.single_turn_metric import (
    evaluate_single_turn_custom_metric,
)

from evaluation.custom.result_adapter import (
    combine_single_turn_results,
)

from evaluation.custom.result_store import (
    CustomMetricResultStore,
)


class UnifiedSingleTurnError(RuntimeError):
    """Raised when unified single-turn evaluation fails."""


SUPPORTED_AGGREGATIONS = {
    "Mean",
    "Median",
    "Minimum",
    "Majority Pass",
    "All Runs Pass",
}


def _get_single_turn_cases(
    dataset: dict[str, Any],
) -> list[dict[str, Any]]:

    if not isinstance(dataset, dict):
        raise UnifiedSingleTurnError(
            "Dataset must be a dictionary."
        )

    cases = dataset.get("test_cases", [])

    if not isinstance(cases, list):
        raise UnifiedSingleTurnError(
            "test_cases must be a list."
        )

    selected = []

    for case in cases:

        if not isinstance(case, dict):
            raise UnifiedSingleTurnError(
                "Each test case must be a dictionary."
            )

        if case.get("mode") == "single_turn":
            selected.append(case)

    return selected


def _resolve_predefined_settings(
    predefined_metrics: list[str],
    metric_settings: dict[str, Any] | None,
) -> dict[str, Any]:

    if metric_settings is None:
        metric_settings = {}

    if not isinstance(metric_settings, dict):
        raise UnifiedSingleTurnError(
            "Metric settings must be a dictionary."
        )

    resolved = deepcopy(METRIC_CATALOG)

    for name, settings in metric_settings.items():

        if name not in resolved:
            raise UnifiedSingleTurnError(
                f"Unknown predefined metric: {name}"
            )

        if not isinstance(settings, dict):
            raise UnifiedSingleTurnError(
                f"Invalid settings for: {name}"
            )

        resolved[name].update(deepcopy(settings))

    for name in predefined_metrics:

        if name not in resolved:
            raise UnifiedSingleTurnError(
                f"Unsupported predefined metric: {name}"
            )

        if not resolved[name].get("enabled", True):
            raise UnifiedSingleTurnError(
                f"Metric is disabled: {name}"
            )

        if "threshold" not in resolved[name]:
            raise UnifiedSingleTurnError(
                f"Missing threshold: {name}"
            )

    return resolved


def _prepare_predefined_dataset(
    dataset: dict[str, Any],
    cases: list[dict[str, Any]],
    predefined_metrics: list[str],
) -> dict[str, Any]:

    selected_cases = []

    for case in cases:

        updated = deepcopy(case)

        plan = deepcopy(
            updated.get("evaluation_plan") or {}
        )

        plan["quality"] = list(predefined_metrics)

        updated["evaluation_plan"] = plan

        selected_cases.append(updated)

    return {
        **dataset,
        "test_cases": selected_cases,
    }


def _aggregate_custom_scores(
    scores: list[float],
    threshold: float,
    method: str,
) -> tuple[float, bool]:

    if not scores:
        raise UnifiedSingleTurnError(
            "Cannot aggregate empty scores."
        )

    if method == "Mean":

        score = statistics.mean(scores)
        passed = score >= threshold

    elif method == "Median":

        score = statistics.median(scores)
        passed = score >= threshold

    elif method == "Minimum":

        score = min(scores)
        passed = score >= threshold

    elif method == "Majority Pass":

        score = statistics.mean(scores)

        passed_count = sum(
            value >= threshold
            for value in scores
        )

        passed = passed_count > len(scores) / 2

    elif method == "All Runs Pass":

        score = statistics.mean(scores)

        passed = all(
            value >= threshold
            for value in scores
        )

    else:

        raise UnifiedSingleTurnError(
            f"Unsupported aggregation: {method}"
        )

    return round(float(score), 4), bool(passed)


def _run_custom_repetitions(
    cases: list[dict[str, Any]],
    metric_configs: list[dict[str, Any]],
    judge_generate: Callable[[str], str],
    repetitions: int,
    aggregation_method: str,
) -> dict[str, Any]:

    raw_results = []
    aggregated_results = []

    for original_case in cases:

        test_case = prepare_single_turn_case(
            original_case
        )

        for config in metric_configs:

            metric_results = []

            for repetition in range(
                1,
                repetitions + 1,
            ):

                result = evaluate_single_turn_custom_metric(
                    test_case=test_case,
                    config=config,
                    judge_generate=judge_generate,
                )

                record = dict(result)

                record["repetition"] = repetition

                raw_results.append(record)

                metric_results.append(record)

            evaluated = [
                item
                for item in metric_results
                if item["status"] == "EVALUATED"
                and item["score"] is not None
            ]

            incomplete = [
                item
                for item in metric_results
                if item["status"] == "NOT_EVALUATED"
            ]

            not_applicable = [
                item
                for item in metric_results
                if item["status"] == "NOT_APPLICABLE"
            ]

            scores = [
                float(item["score"])
                for item in evaluated
            ]

            threshold = float(
                config["threshold"]
            )

            if scores:

                score, passed = _aggregate_custom_scores(
                    scores=scores,
                    threshold=threshold,
                    method=aggregation_method,
                )

                status = (
                    "PARTIALLY_EVALUATED"
                    if incomplete
                    else "EVALUATED"
                )

                if incomplete:
                    passed = None

            elif len(not_applicable) == repetitions:

                score = None
                passed = None
                status = "NOT_APPLICABLE"

            else:

                score = None
                passed = None
                status = "NOT_EVALUATED"

            reasons = [
                str(item.get("reason") or "")
                for item in evaluated
                if item.get("reason")
            ]

            if not reasons:
                reasons = [
                    str(item.get("reason") or "")
                    for item in metric_results
                    if item.get("reason")
                ]

            aggregated_results.append({
                "test_id": test_case["id"],
                "metric_id": config["metric_id"],
                "metric": config["name"],
                "evaluation_mode": "single_turn",
                "status": status,
                "score": score,
                "threshold": threshold,
                "passed": passed,
                "reason": " | ".join(
                    dict.fromkeys(reasons)
                ),
                "aggregation": aggregation_method,
                "successful_runs": len(evaluated),
                "requested_runs": repetitions,
                "error_count": len(incomplete),
                "unstable": (
                    statistics.pstdev(scores) > 0.15
                    if len(scores) > 1
                    else False
                ),
            })

    return {
        "status": (
            "COMPLETED"
            if all(
                item["status"] in {
                    "EVALUATED",
                    "NOT_APPLICABLE",
                }
                for item in aggregated_results
            )
            else "PARTIALLY_COMPLETED"
        ),
        "total_results": len(aggregated_results),
        "raw_results": raw_results,
        "results": aggregated_results,
    }


def run_unified_single_turn(
    normalized_dataset: dict[str, Any],
    metric_settings: dict[str, Any] | None = None,
    predefined_metrics: list[str] | None = None,
    custom_metric_ids: list[str] | None = None,
    judge_provider: str = "GitHub Copilot CLI",
    judge_generate: Callable[[str], str] | None = None,
    registry: CustomMetricRegistry | None = None,
    repetitions: int = 1,
    aggregation_method: str = "Mean",
    judge_model: str | None = None,
) -> dict[str, Any]:

    predefined_metrics = list(
        dict.fromkeys(predefined_metrics or [])
    )

    custom_metric_ids = list(
        dict.fromkeys(custom_metric_ids or [])
    )

    if not predefined_metrics and not custom_metric_ids:
        raise UnifiedSingleTurnError(
            "Select at least one metric."
        )

    if type(repetitions) is not int or repetitions < 1:
        raise UnifiedSingleTurnError(
            "Repetitions must be a positive integer."
        )

    if aggregation_method not in SUPPORTED_AGGREGATIONS:
        raise UnifiedSingleTurnError(
            "Unsupported aggregation method."
        )

    cases = _get_single_turn_cases(
        normalized_dataset
    )

    if not cases:
        raise UnifiedSingleTurnError(
            "No single-turn scenarios found."
        )

    settings = _resolve_predefined_settings(
        predefined_metrics,
        metric_settings,
    )

    if registry is None:
        registry = CustomMetricRegistry()

    custom_configs = []

    if custom_metric_ids:

        custom_configs = registry.resolve_metrics(
            metric_ids=custom_metric_ids,
            evaluation_mode="single_turn",
        )

    predefined_result = None
    custom_result = None

    errors = []

    # ---------------------------------------
    # PREDEFINED DEEPEVAL
    # ---------------------------------------

    if predefined_metrics:

        try:

            selected_dataset = _prepare_predefined_dataset(
                normalized_dataset,
                cases,
                predefined_metrics,
            )

            predefined_result = run_unified_deepeval(
                normalized_dataset=selected_dataset,
                metric_settings=settings,
                judge_provider=judge_provider,
                judge_model=judge_model,
                repetitions=repetitions,
                aggregation_method=aggregation_method,
            )

        except Exception as error:

            errors.append({
                "engine": "deepeval",
                "error": str(error),
            })

    # ---------------------------------------
    # RUN ID
    # ---------------------------------------

    if predefined_result is not None:

        run_id = predefined_result["run_id"]

    else:

        run_id = create_run_id()

        RunStore(run_id=run_id)

    # ---------------------------------------
    # CUSTOM METRICS
    # ---------------------------------------

    if custom_configs:

        try:

            selected_judge = judge_generate

            if selected_judge is None:

                if judge_provider != "GitHub Copilot CLI":
                    raise UnifiedSingleTurnError(
                        "Provide judge_generate for "
                        f"provider: {judge_provider}"
                    )

                from providers.copilot_cli import CopilotCLI

                client = CopilotCLI()

                selected_judge = client.generate

            custom_result = _run_custom_repetitions(
                cases=cases,
                metric_configs=custom_configs,
                judge_generate=selected_judge,
                repetitions=repetitions,
                aggregation_method=aggregation_method,
            )

            if custom_result["status"] != "COMPLETED":
                errors.append({
                    "engine": "custom_single_turn",
                    "error": "Some custom evaluations were incomplete.",
                })

        except Exception as error:

            errors.append({
                "engine": "custom_single_turn",
                "error": str(error),
            })

    # ---------------------------------------
    # COMBINE RESULTS
    # ---------------------------------------

    deepeval_dataframe = None

    if predefined_result is not None:

        deepeval_dataframe = predefined_result.get(
            "aggregated_results"
        )

    custom_records = (
        custom_result["results"]
        if custom_result is not None
        else []
    )

    unified_results = combine_single_turn_results(
        deepeval_results=deepeval_dataframe,
        custom_results=custom_records,
        judge_provider=judge_provider,
    )

    normalized_custom_results = (
        combine_single_turn_results(
            custom_results=custom_records,
            judge_provider=judge_provider,
        )
    )

    # ---------------------------------------
    # SAVE CUSTOM RESULTS
    # ---------------------------------------

    custom_results_saved = False

    if custom_result is not None:

        try:

            result_store = CustomMetricResultStore(
                run_id=run_id
            )

            result_store.save_results(
                normalized_custom_results
            )

            custom_results_saved = True

        except Exception as error:

            errors.append({
                "engine": "custom_result_storage",
                "error": str(error),
            })

    # ---------------------------------------
    # FINAL STATUS
    # ---------------------------------------

    completed = (
        predefined_result is not None
        or custom_result is not None
    )

    if errors:

        status = (
            "PARTIALLY_COMPLETED"
            if completed
            else "FAILED"
        )

    else:

        status = "COMPLETED"

    return {
        "status": status,
        "evaluation_mode": "single_turn",
        "run_id": run_id,
        "custom_results_saved": custom_results_saved,
        "total_test_cases": len(cases),
        "predefined_metrics": predefined_metrics,
        "custom_metric_ids": custom_metric_ids,
        "judge_provider": judge_provider,
        "repetitions": repetitions,
        "aggregation_method": aggregation_method,
        "predefined_result": predefined_result,
        "custom_result": custom_result,
        "normalized_custom_results": (
            normalized_custom_results.to_dict(
                orient="records"
            )
        ),
        "unified_results": unified_results,
        "errors": errors,
    }