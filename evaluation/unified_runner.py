from __future__ import annotations

from typing import Any

import pandas as pd

from core.evaluation_router import route_dataset

from evaluation.unified_adapter import (
    prepare_deepeval_dataframe,
    get_deepeval_checks,
)



class UnifiedRunnerError(ValueError):
    """Raised when unified evaluation cannot run."""


def prepare_unified_deepeval_run(
    normalized_dataset: dict[str, Any],
    metric_settings: dict[str, Any],
) -> dict[str, Any]:
    """
    Prepare single-turn DeepEval execution.

    This function does not call the judge.
    """

    routing = route_dataset(normalized_dataset)

    jobs = [
        job
        for job in routing["jobs"]
        if job["engine"] == "deepeval"
    ]

    if not jobs:
        raise UnifiedRunnerError(
            "No single-turn DeepEval jobs were found."
        )

    dataframe = prepare_deepeval_dataframe(jobs)

    metric_config_by_test = get_deepeval_checks(jobs)

    if dataframe.empty:
        raise UnifiedRunnerError(
            "No valid single-turn cases are available."
        )

    if not isinstance(metric_settings, dict):
        raise UnifiedRunnerError(
            "Metric settings must be a dictionary."
        )

    missing_metrics = set()

    for test_id, metrics in metric_config_by_test.items():

        for metric_name in metrics:

            config = metric_settings.get(metric_name)

            if not isinstance(config, dict):
                missing_metrics.add(metric_name)
                continue

            if "threshold" not in config:
                missing_metrics.add(metric_name)

    if missing_metrics:
        raise UnifiedRunnerError(
            "Missing metric configuration for: "
            + ", ".join(sorted(missing_metrics))
        )

    return {
        "dataframe": dataframe,
        "metric_config_by_test": metric_config_by_test,
        "metric_settings": metric_settings,
        "jobs": jobs,
        "total_cases": len(dataframe),
    }


def run_unified_deepeval(
    normalized_dataset: dict[str, Any],
    metric_settings: dict[str, Any],
    judge_provider: str = "GitHub Copilot CLI",
    judge_model: str | None = None,
    repetitions: int = 1,
    aggregation_method: str = "Mean",
    instability_threshold: float = 0.15,
    existing_run_id: str | None = None,
    progress_callback=None,
    retry_not_evaluated: bool = False,
) -> dict[str, Any]:
    """
    Execute routed single-turn quality evaluations
    using the existing DeepEval engine.

    Multi-turn, Guardrails, and Red Team jobs
    remain outside this function.
    """

    if repetitions < 1:
        raise UnifiedRunnerError(
            "Repetitions must be at least 1."
        )

    prepared = prepare_unified_deepeval_run(
        normalized_dataset=normalized_dataset,
        metric_settings=metric_settings,
    )

    # DeepEval is only required when a quality evaluation is executed.
    # Importing UI/history/guardrails must not require judge dependencies.
    from evaluation.engine import run_evaluation

    run_id, raw_results, aggregated_results = run_evaluation(
        dataframe=prepared["dataframe"],
        metric_config_by_test=prepared[
            "metric_config_by_test"
        ],
        metric_settings=prepared["metric_settings"],
        repetitions=repetitions,
        aggregation_method=aggregation_method,
        instability_threshold=instability_threshold,
        existing_run_id=existing_run_id,
        progress_callback=progress_callback,
        judge_provider=judge_provider,
        judge_model=judge_model,
        retry_not_evaluated=retry_not_evaluated,
    )

    return {
        "run_id": run_id,
        "total_cases": prepared["total_cases"],
        "raw_results": raw_results,
        "aggregated_results": aggregated_results,
        "engine": "deepeval",
    }