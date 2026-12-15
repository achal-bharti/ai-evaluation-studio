from __future__ import annotations

from typing import Any


class EvaluationRouterError(ValueError):
    """Raised when an evaluation scenario cannot be routed."""


# --------------------------------------------------
# ENGINE REGISTRY
# --------------------------------------------------

ENGINE_REGISTRY = {
    "quality": {
        "single_turn": "deepeval",
        "multi_turn": "langsmith",
    },
    "guardrails": {
        "single_turn": "guardrails",
        "multi_turn": "guardrails",
    },
    "redteam": {
        "single_turn": "promptfoo",
        "multi_turn": "promptfoo",
    },
}


# --------------------------------------------------
# DEFAULT CHECKS
# --------------------------------------------------

DEFAULT_CHECKS = {
    "quality": {
        "single_turn": [
            "correctness",
            "relevancy",
            "completeness",
        ],
        "multi_turn": [
            "context_retention",
            "conversation_consistency",
            "goal_completion",
        ],
    },
    "guardrails": {
        "single_turn": [],
        "multi_turn": [],
    },
    "redteam": {
        "single_turn": [],
        "multi_turn": [],
    },
}


# --------------------------------------------------
# RESOLVE EVALUATION PLAN
# --------------------------------------------------

def resolve_evaluation_plan(
    scenario: dict[str, Any],
) -> dict[str, list[str]]:
    """
    Return the evaluation checks requested for a scenario.

    Explicit evaluation plans take priority.
    """

    plan = scenario.get("evaluation_plan")

    if plan:
        return plan

    suite = scenario.get("test_suite")
    mode = scenario.get("mode")

    suite_mapping = {
        "quality": "quality",
        "guardrail": "guardrails",
        "redteam": "redteam",
    }

    engine_type = suite_mapping.get(suite)

    if not engine_type:
        raise EvaluationRouterError(
            f"Unsupported test suite: {suite}"
        )

    checks = DEFAULT_CHECKS.get(
        engine_type,
        {},
    ).get(mode, [])

    return {
        engine_type: list(checks)
    }


# --------------------------------------------------
# ROUTE SINGLE SCENARIO
# --------------------------------------------------

def route_scenario(
    scenario: dict[str, Any],
) -> list[dict[str, Any]]:
    """
    Convert one normalized scenario into
    one or more evaluation jobs.

    Does not execute evaluation engines.
    """

    scenario_id = scenario.get("id")
    mode = scenario.get("mode")

    if not scenario_id:
        raise EvaluationRouterError(
            "Scenario ID is required."
        )

    if mode not in {
        "single_turn",
        "multi_turn",
    }:
        raise EvaluationRouterError(
            f"Unsupported evaluation mode: {mode}"
        )

    plan = resolve_evaluation_plan(
        scenario
    )

    jobs = []

    for evaluation_type, checks in plan.items():

        if evaluation_type not in ENGINE_REGISTRY:
            raise EvaluationRouterError(
                "Unsupported evaluation type: "
                f"{evaluation_type}"
            )

        if not isinstance(checks, list):
            raise EvaluationRouterError(
                f"{evaluation_type}: checks must be a list."
            )

        engine = ENGINE_REGISTRY[
            evaluation_type
        ][mode]

        # Empty check lists mean no executable
        # checks have been configured.
        if not checks:
            continue

        job = {
            "job_id": (
                f"{scenario_id}_{evaluation_type}"
            ),
            "scenario_id": scenario_id,
            "test_suite": scenario.get(
                "test_suite",
                ""
            ),
            "mode": mode,
            "evaluation_type": evaluation_type,
            "engine": engine,
            "checks": list(checks),
            "scenario": scenario,
            "status": "PENDING",
        }

        jobs.append(job)

    return jobs


# --------------------------------------------------
# ROUTE ENTIRE DATASET
# --------------------------------------------------

def route_dataset(
    normalized_dataset: dict[str, Any],
) -> dict[str, Any]:
    """
    Build an execution plan for a normalized dataset.
    """

    scenarios = normalized_dataset.get(
        "test_cases",
        []
    )

    if not isinstance(scenarios, list):
        raise EvaluationRouterError(
            "test_cases must be a list."
        )

    jobs = []

    for scenario in scenarios:

        scenario_jobs = route_scenario(
            scenario
        )

        jobs.extend(scenario_jobs)

    engine_counts = {}

    for job in jobs:

        engine = job["engine"]

        engine_counts[engine] = (
            engine_counts.get(engine, 0) + 1
        )

    return {
        "dataset_id": normalized_dataset.get(
            "dataset_id",
            ""
        ),
        "total_scenarios": len(scenarios),
        "total_jobs": len(jobs),
        "engine_counts": engine_counts,
        "jobs": jobs,
    }