from __future__ import annotations

from typing import Any, Callable

from evaluation.multi_turn.metric_registry import (
    MultiTurnMetricRegistry,
)

from evaluation.multi_turn.metric_factory import (
    create_metric_evaluators,
)

from evaluation.multi_turn.runner import (
    run_langsmith_evaluation,
)


class PlanAwareRunnerError(RuntimeError):
    """Raised when evaluation planning or execution fails."""


def _get_metric_ids(
    job: dict[str, Any],
) -> list[str]:
    """
    Extract selected metric IDs from a routed job.
    """

    if not isinstance(job, dict):
        raise PlanAwareRunnerError(
            "Evaluation job must be a dictionary."
        )

    checks = job.get("checks", [])

    if not isinstance(checks, list):
        raise PlanAwareRunnerError(
            "Job checks must be a list."
        )

    metric_ids = []

    for metric_id in checks:

        if (
            not isinstance(metric_id, str)
            or not metric_id.strip()
        ):
            raise PlanAwareRunnerError(
                "Metric IDs must be nonempty strings."
            )

        metric_id = metric_id.strip()

        if metric_id not in metric_ids:
            metric_ids.append(metric_id)

    return metric_ids


def prepare_plan_aware_jobs(
    routed_jobs: list[dict[str, Any]],
    registry: MultiTurnMetricRegistry | None = None,
) -> list[dict[str, Any]]:
    """
    Validate and prepare multi-turn quality jobs.

    Only LangSmith jobs are selected.

    No evaluations or API calls are performed.
    """

    if not isinstance(routed_jobs, list):
        raise PlanAwareRunnerError(
            "Routed jobs must be a list."
        )

    if registry is None:
        registry = MultiTurnMetricRegistry()

    prepared = []

    seen_job_ids = set()

    for job in routed_jobs:

        if not isinstance(job, dict):
            raise PlanAwareRunnerError(
                "Each routed job must be a dictionary."
            )

        if job.get("engine") != "langsmith":
            continue

        job_id = job.get("job_id")

        if not isinstance(job_id, str) or not job_id:
            raise PlanAwareRunnerError(
                "LangSmith job ID is required."
            )

        if job_id in seen_job_ids:
            raise PlanAwareRunnerError(
                f"Duplicate evaluation job: {job_id}"
            )

        seen_job_ids.add(job_id)

        scenario_id = job.get("scenario_id")

        if not isinstance(scenario_id, str) or not scenario_id:
            raise PlanAwareRunnerError(
                "Scenario ID is required."
            )

        if job.get("mode") != "multi_turn":
            raise PlanAwareRunnerError(
                f"{scenario_id}: Expected multi_turn mode."
            )

        metric_ids = _get_metric_ids(job)

        if not metric_ids:
            raise PlanAwareRunnerError(
                f"{scenario_id}: No metrics selected."
            )

        # Resolve IDs and reject unknown or disabled metrics.
        configurations = registry.resolve_metrics(
            metric_ids
        )

        prepared.append({
            "job": job,
            "job_id": job_id,
            "scenario_id": scenario_id,
            "metric_ids": metric_ids,
            "metric_configs": configurations,
        })

    return prepared


def run_plan_aware_evaluation(
    routed_jobs: list[dict[str, Any]],
    registry: MultiTurnMetricRegistry | None = None,
    judge_generate: Callable[[str], str] | None = None,
    dry_run: bool = True,
) -> dict[str, Any]:
    """
    Execute only the metrics selected for each conversation.

    Uses:
    - MultiTurnMetricRegistry
    - Dynamic Metric Factory
    - Existing LangSmith Local runner

    Each conversation is evaluated independently.

    dry_run=True:
        Validate plans without executing evaluators.

    dry_run=False:
        Execute selected metrics locally.

    LangSmith results are not uploaded.
    """

    if registry is None:
        registry = MultiTurnMetricRegistry()

    prepared_jobs = prepare_plan_aware_jobs(
        routed_jobs=routed_jobs,
        registry=registry,
    )

    if not prepared_jobs:
        raise PlanAwareRunnerError(
            "No multi-turn quality jobs were found."
        )

    execution_plan = [
        {
            "scenario_id": item["scenario_id"],
            "job_id": item["job_id"],
            "metrics": list(item["metric_ids"]),
        }
        for item in prepared_jobs
    ]

    if dry_run:
        return {
            "status": "PREPARED",
            "engine": "langsmith_local",
            "total_conversations": len(prepared_jobs),
            "execution_plan": execution_plan,
            "normalized_results": [],
            "errors": [],
        }

    normalized_results = []
    errors = []

    for item in prepared_jobs:

        scenario_id = item["scenario_id"]

        try:
            # Create only this conversation's evaluators.
            evaluators = create_metric_evaluators(
                metric_ids=item["metric_ids"],
                registry=registry,
                judge_generate=judge_generate,
            )

            # Run only this conversation.
            result = run_langsmith_evaluation(
                routed_jobs=[item["job"]],
                evaluators=evaluators,
                dry_run=False,
            )

            for finding in result.get(
                "normalized_results", []
            ):

                normalized_results.append(
                    dict(finding)
                )

        except Exception as error:

            errors.append({
                "scenario_id": scenario_id,
                "error": str(error),
            })

    status = (
        "COMPLETED"
        if not errors
        else (
            "PARTIALLY_COMPLETED"
            if normalized_results
            else "FAILED"
        )
    )

    return {
        "status": status,
        "engine": "langsmith_local",
        "total_conversations": len(prepared_jobs),
        "execution_plan": execution_plan,
        "normalized_results": normalized_results,
        "errors": errors,
    }