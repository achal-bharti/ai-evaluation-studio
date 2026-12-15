from __future__ import annotations

from typing import Any

import pandas as pd

from evaluation.metrics.catalog import METRIC_CATALOG


class UnifiedAdapterError(ValueError):
    """Raised when a scenario cannot be adapted."""


# --------------------------------------------------
# UNIFIED JSON TO METRIC STUDIO NAME MAPPING
# --------------------------------------------------

METRIC_NAME_MAPPING = {
    "correctness": "Correctness",
    "relevancy": "Relevancy",
    "completeness": "Completeness",
    "groundedness": "Reference Groundedness",
    "reference_groundedness": "Reference Groundedness",
    "reasoning_quality": "Reasoning Quality",
    "unanswerable_handling": "Unanswerable Handling",
    "hallucination_avoidance": "Hallucination Avoidance",
}


# --------------------------------------------------
# HELPER: CONVERT VALUES TO TEXT
# --------------------------------------------------

def text_or_empty(value: Any) -> str:
    """
    Convert a value to text without converting
    None into the literal string 'None'.
    """

    if value is None:
        return ""

    if isinstance(value, str):
        return value.strip()

    return str(value).strip()


# --------------------------------------------------
# HELPER: RESOLVE METRIC NAME
# --------------------------------------------------

def resolve_metric_name(metric_name: str) -> str:
    """
    Convert Unified JSON metric identifiers into
    the exact names used by Metric Studio.
    """

    name = text_or_empty(metric_name)

    if not name:
        raise UnifiedAdapterError(
            "Metric name cannot be empty."
        )

    # Already matches the existing catalog.
    if name in METRIC_CATALOG:
        return name

    normalized_name = (
        name.lower()
        .replace(" ", "_")
        .replace("-", "_")
    )

    resolved_name = METRIC_NAME_MAPPING.get(
        normalized_name
    )

    if not resolved_name:
        raise UnifiedAdapterError(
            f"Unknown metric: {metric_name}. "
            "Select a metric supported by Metric Studio."
        )

    if resolved_name not in METRIC_CATALOG:
        raise UnifiedAdapterError(
            f"Metric is not available: {resolved_name}"
        )

    return resolved_name


# --------------------------------------------------
# PREPARE DEEPEVAL DATAFRAME
# --------------------------------------------------

def prepare_deepeval_dataframe(
    jobs: list[dict[str, Any]],
) -> pd.DataFrame:
    """
    Convert routed single-turn DeepEval jobs into
    the existing evaluation engine's DataFrame format.

    Does not execute DeepEval or call an LLM.

    Important:
    model_input_context and reference_context
    are not necessarily the same information.
    """

    rows = []

    columns = [
        "id",
        "test_type",
        "test_category",
        "question",
        "expected_output",
        "actual_output",
        "reference_context",
    ]

    for job in jobs:

        if job.get("engine") != "deepeval":
            continue

        if job.get("mode") != "single_turn":
            raise UnifiedAdapterError(
                "DeepEval adapter currently supports "
                "single-turn scenarios only."
            )

        scenario = job.get("scenario", {})

        if not isinstance(scenario, dict):
            raise UnifiedAdapterError(
                "Invalid scenario structure."
            )

        turns = scenario.get("turns", [])

        if not isinstance(turns, list) or len(turns) != 1:
            raise UnifiedAdapterError(
                "Single-turn scenario must contain "
                "exactly one turn."
            )

        turn = turns[0]

        if not isinstance(turn, dict):
            raise UnifiedAdapterError(
                "Invalid turn structure."
            )

        test_id = text_or_empty(
            scenario.get("id")
        )

        question = text_or_empty(
            turn.get("user_input")
        )

        actual_output = text_or_empty(
            turn.get("actual_output")
        )

        expected_output = text_or_empty(
            turn.get("expected_output")
        )

        if not test_id:
            raise UnifiedAdapterError(
                "Test ID is required."
            )

        if not question:
            raise UnifiedAdapterError(
                f"{test_id}: User input is required."
            )

        if not actual_output:
            raise UnifiedAdapterError(
                f"{test_id}: Missing chatbot response."
            )

        # ------------------------------------------
        # AUTHORITATIVE REFERENCE CONTEXT
        # ------------------------------------------

        # Reference evidence must be explicitly
        # provided. Do not automatically treat
        # model-visible context as ground truth.

        reference_context = text_or_empty(
            turn.get(
                "reference_context",
                scenario.get("reference_context", "")
            )
        )

        rows.append(
            {
                "id": test_id,
                "test_type": text_or_empty(
                    scenario.get("test_type")
                ),
                "test_category": text_or_empty(
                    scenario.get("test_category")
                ),
                "question": question,
                "expected_output": expected_output,
                "actual_output": actual_output,
                "reference_context": reference_context,
            }
        )

    return pd.DataFrame(
        rows,
        columns=columns,
    )


# --------------------------------------------------
# GET DEEPEVAL METRICS
# --------------------------------------------------

def get_deepeval_checks(
    jobs: list[dict[str, Any]],
) -> dict[str, list[str]]:
    """
    Convert Unified JSON metric identifiers into
    the exact names used by the existing Metric Studio.

    Unknown metrics raise an error instead of
    being silently skipped by the engine.
    """

    metric_mapping = {}

    for job in jobs:

        if job.get("engine") != "deepeval":
            continue

        scenario_id = text_or_empty(
            job.get("scenario_id")
        )

        if not scenario_id:
            raise UnifiedAdapterError(
                "Routed job is missing scenario_id."
            )

        checks = job.get("checks", [])

        if not isinstance(checks, list):
            raise UnifiedAdapterError(
                f"{scenario_id}: Checks must be a list."
            )

        resolved_metrics = []

        for metric_name in checks:

            resolved_name = resolve_metric_name(
                metric_name
            )

            if resolved_name not in resolved_metrics:
                resolved_metrics.append(
                    resolved_name
                )

        if not resolved_metrics:
            raise UnifiedAdapterError(
                f"{scenario_id}: No DeepEval metrics selected."
            )

        metric_mapping[scenario_id] = (
            resolved_metrics
        )

    return metric_mapping