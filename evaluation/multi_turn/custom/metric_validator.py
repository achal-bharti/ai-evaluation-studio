from __future__ import annotations

import math
import re
from typing import Any


class MetricValidationError(ValueError):
    """Raised when a custom metric configuration is invalid."""


VALID_LEVELS = {
    "turn",
    "conversation",
}

VALID_METHODS = {
    "llm_judge",
}

VALID_REQUIRED_FIELDS = {
    "turns",
    "conversation_goal",
    "model_input_context",
    "attachments",
    "tool_calls",
    "reference_context",
}


def validate_metric_config(
    config: dict[str, Any],
) -> dict[str, Any]:
    """
    Validate and normalize a user-defined metric.

    Returns a normalized configuration.

    Does not execute evaluations or save files.
    """

    if not isinstance(config, dict):
        raise MetricValidationError(
            "Metric configuration must be a dictionary."
        )

    # ------------------------------------------
    # METRIC NAME
    # ------------------------------------------

    name = config.get("name", "")

    if not isinstance(name, str) or not name.strip():
        raise MetricValidationError(
            "Metric name is required."
        )

    name = name.strip()

    if len(name) > 100:
        raise MetricValidationError(
            "Metric name cannot exceed 100 characters."
        )

    # ------------------------------------------
    # DESCRIPTION
    # ------------------------------------------

    description = config.get("description", "")

    if not isinstance(description, str):
        raise MetricValidationError(
            "Description must be text."
        )

    # ------------------------------------------
    # EVALUATION INSTRUCTIONS
    # ------------------------------------------

    instructions = config.get("instructions", "")

    if (
        not isinstance(instructions, str)
        or not instructions.strip()
    ):
        raise MetricValidationError(
            "Evaluation instructions are required."
        )

    if len(instructions) > 10000:
        raise MetricValidationError(
            "Evaluation instructions are too long."
        )

    # ------------------------------------------
    # EVALUATION LEVEL
    # ------------------------------------------

    evaluation_level = config.get(
        "evaluation_level",
        "conversation",
    )

    if evaluation_level not in VALID_LEVELS:
        raise MetricValidationError(
            "Evaluation level must be turn or conversation."
        )

    # ------------------------------------------
    # EVALUATION METHOD
    # ------------------------------------------

    evaluation_method = config.get(
        "evaluation_method",
        "llm_judge",
    )

    if evaluation_method not in VALID_METHODS:
        raise MetricValidationError(
            "Unsupported evaluation method."
        )

    # ------------------------------------------
    # THRESHOLD
    # ------------------------------------------

    threshold = config.get("threshold", 0.7)

    if (
        isinstance(threshold, bool)
        or not isinstance(threshold, (int, float))
        or not math.isfinite(threshold)
        or not 0 <= threshold <= 1
    ):
        raise MetricValidationError(
            "Threshold must be a number between 0 and 1."
        )

    # ------------------------------------------
    # REQUIRED FIELDS
    # ------------------------------------------

    required_fields = config.get(
        "required_fields",
        ["turns"],
    )

    if not isinstance(required_fields, list):
        raise MetricValidationError(
            "Required fields must be a list."
        )

    for field in required_fields:

        if field not in VALID_REQUIRED_FIELDS:
            raise MetricValidationError(
                f"Unsupported required field: {field}"
            )

    required_fields = list(
        dict.fromkeys(required_fields)
    )

    # ------------------------------------------
    # ENABLED STATUS
    # ------------------------------------------

    enabled = config.get("enabled", True)

    if not isinstance(enabled, bool):
        raise MetricValidationError(
            "Enabled must be True or False."
        )

    # ------------------------------------------
    # METRIC IDENTIFIER
    # ------------------------------------------

    metric_id = config.get("metric_id", "")

    if metric_id is None:
        metric_id = ""

    if not isinstance(metric_id, str):
        raise MetricValidationError(
            "Metric ID must be text."
        )

    metric_id = metric_id.strip()

    if metric_id and not re.fullmatch(
        r"[A-Za-z0-9_-]{1,100}",
        metric_id,
    ):
        raise MetricValidationError(
            "Metric ID contains unsupported characters."
        )

    # ------------------------------------------
    # NORMALIZED CONFIGURATION
    # ------------------------------------------

    return {
        "metric_id": metric_id,
        "name": name,
        "description": description.strip(),
        "evaluation_level": evaluation_level,
        "evaluation_method": evaluation_method,
        "instructions": instructions.strip(),
        "required_fields": required_fields,
        "threshold": float(threshold),
        "enabled": enabled,
    }