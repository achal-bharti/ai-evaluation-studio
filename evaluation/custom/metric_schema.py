from __future__ import annotations

import math
import re
from typing import Any


class CustomMetricSchemaError(ValueError):
    """Raised when a custom metric configuration is invalid."""


VALID_MODES = {
    "single_turn",
    "multi_turn",
}

VALID_METHODS = {
    "llm_judge",
}

VALID_LEVELS = {
    "single_turn": {"response"},
    "multi_turn": {"turn", "conversation"},
}

VALID_REQUIRED_FIELDS = {
    "single_turn": {
        "input",
        "actual_output",
        "expected_output",
        "reference_context",
    },
    "multi_turn": {
        "turns",
        "conversation_goal",
        "model_input_context",
        "attachments",
        "tool_calls",
        "reference_context",
    },
}


def validate_custom_metric_schema(
    config: dict[str, Any],
) -> dict[str, Any]:
    """
    Validate and normalize a custom metric configuration.

    Supports both single-turn and multi-turn metrics.

    Does not execute evaluations or save configurations.
    """

    if not isinstance(config, dict):
        raise CustomMetricSchemaError(
            "Metric configuration must be a dictionary."
        )

    # ------------------------------------------
    # EVALUATION MODE
    # ------------------------------------------

    mode = config.get(
        "evaluation_mode",
        "single_turn",
    )

    if mode not in VALID_MODES:
        raise CustomMetricSchemaError(
            "Evaluation mode must be single_turn or multi_turn."
        )

    # ------------------------------------------
    # METRIC NAME
    # ------------------------------------------

    name = config.get("name", "")

    if not isinstance(name, str) or not name.strip():
        raise CustomMetricSchemaError(
            "Metric name is required."
        )

    name = name.strip()

    if len(name) > 100:
        raise CustomMetricSchemaError(
            "Metric name cannot exceed 100 characters."
        )

    # ------------------------------------------
    # DESCRIPTION
    # ------------------------------------------

    description = config.get("description", "")

    if not isinstance(description, str):
        raise CustomMetricSchemaError(
            "Description must be text."
        )

    # ------------------------------------------
    # EVALUATION INSTRUCTIONS
    # ------------------------------------------

    instructions = config.get("instructions", "")

    if not isinstance(instructions, str) or not instructions.strip():
        raise CustomMetricSchemaError(
            "Evaluation instructions are required."
        )

    instructions = instructions.strip()

    if len(instructions) > 10000:
        raise CustomMetricSchemaError(
            "Evaluation instructions cannot exceed 10000 characters."
        )

    # ------------------------------------------
    # EVALUATION LEVEL
    # ------------------------------------------

    default_level = (
        "response"
        if mode == "single_turn"
        else "conversation"
    )

    level = config.get(
        "evaluation_level",
        default_level,
    )

    if level not in VALID_LEVELS[mode]:
        raise CustomMetricSchemaError(
            f"Invalid evaluation level '{level}' "
            f"for {mode}."
        )

    # ------------------------------------------
    # EVALUATION METHOD
    # ------------------------------------------

    method = config.get(
        "evaluation_method",
        "llm_judge",
    )

    if method not in VALID_METHODS:
        raise CustomMetricSchemaError(
            "Only llm_judge is currently supported."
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
        raise CustomMetricSchemaError(
            "Threshold must be a number between 0 and 1."
        )

    # ------------------------------------------
    # REQUIRED FIELDS
    # ------------------------------------------

    default_fields = (
        ["input", "actual_output"]
        if mode == "single_turn"
        else ["turns"]
    )

    required_fields = config.get(
        "required_fields",
        default_fields,
    )

    if not isinstance(required_fields, list):
        raise CustomMetricSchemaError(
            "Required fields must be a list."
        )

    supported_fields = VALID_REQUIRED_FIELDS[mode]

    for field in required_fields:

        if not isinstance(field, str):
            raise CustomMetricSchemaError(
                "Required field names must be strings."
            )

        if field not in supported_fields:
            raise CustomMetricSchemaError(
                f"Unsupported field '{field}' for {mode}."
            )

    required_fields = list(
        dict.fromkeys(required_fields)
    )

    # ------------------------------------------
    # ENABLED STATUS
    # ------------------------------------------

    enabled = config.get("enabled", True)

    if not isinstance(enabled, bool):
        raise CustomMetricSchemaError(
            "Enabled must be True or False."
        )

    # ------------------------------------------
    # METRIC IDENTIFIER
    # ------------------------------------------

    metric_id = config.get("metric_id", "")

    if metric_id is None:
        metric_id = ""

    if not isinstance(metric_id, str):
        raise CustomMetricSchemaError(
            "Metric ID must be text."
        )

    metric_id = metric_id.strip()

    if metric_id and not re.fullmatch(
        r"[A-Za-z0-9_-]{1,100}",
        metric_id,
    ):
        raise CustomMetricSchemaError(
            "Metric ID contains unsupported characters."
        )

    # ------------------------------------------
    # NORMALIZED CONFIGURATION
    # ------------------------------------------

    return {
        "metric_id": metric_id,
        "name": name,
        "description": description.strip(),
        "evaluation_mode": mode,
        "evaluation_level": level,
        "evaluation_method": method,
        "instructions": instructions,
        "required_fields": required_fields,
        "threshold": float(threshold),
        "enabled": enabled,
    }