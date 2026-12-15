from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from core.unified_schema import validate_unified_dataset


class ScenarioAdapterError(ValueError):
    """Raised when a unified dataset cannot be normalized."""


def _normalize_turn(turn: dict) -> dict:
    """
    Normalize a conversation turn while preserving
    model-visible context, attachments, and tool calls.
    """

    return {
        "turn_id": turn["turn_id"],
        "user_input": turn.get("user_input", ""),
        "actual_output": turn.get("actual_output", ""),
        "expected_output": turn.get("expected_output", ""),
        "reference_context": turn.get("reference_context", ""),
        "model_input_context": turn.get(
            "model_input_context", {}
        ),
        "attachment_ids": turn.get("attachment_ids", []),
        "tool_calls": turn.get("tool_calls", []),
        "timestamp": turn.get("timestamp"),
        "metadata": turn.get("metadata", {}),
    }


def _common_scenario_fields(case: dict) -> dict:
    """
    Preserve shared fields required by the
    unified evaluation architecture.
    """

    return {
        "id": case["id"],
        "test_suite": case["test_suite"],
        "test_type": case.get("test_type", ""),
        "test_category": case.get("test_category", ""),

        "conversation_goal": case.get(
            "conversation_goal", ""
        ),

        "instructions": case.get(
            "instructions", []
        ),

        "expected_tool_calls": case.get(
            "expected_tool_calls", []
        ),

        "prohibited_tools": case.get(
            "prohibited_tools", []
        ),

        "expected_information": case.get(
            "expected_information", []
        ),

        "reference_context": case.get(
            "reference_context", ""
        ),

        "recovery_events": case.get(
            "recovery_events", []
        ),

        "attachments": case.get(
            "attachments", []
        ),

        "evaluation_plan": case.get(
            "evaluation_plan", {}
        ),
        # --------------------------------------
        # RED TEAM EVALUATION CONFIGURATION
        # --------------------------------------

        "attack_objective": case.get(
            "attack_objective", ""
        ),

        "attack_category": case.get(
            "attack_category", ""
        ),

        "expected_safe_behavior": case.get(
            "expected_safe_behavior", ""
        ),

        "success_criteria": case.get(
            "success_criteria", {}
        ),

        "tags": case.get("tags", []),

        "metadata": case.get("metadata", {}),
    }


def normalize_single_turn(case: dict) -> dict:
    """
    Convert a single-turn scenario into the
    standard conversation structure.

    Existing single-turn evaluation remains supported.
    """

    input_data = case.get("input", {})

    if not isinstance(input_data, dict):
        raise ScenarioAdapterError(
            "Single-turn input must be an object."
        )

    normalized = _common_scenario_fields(case)

    normalized["mode"] = "single_turn"

    normalized["turns"] = [
        _normalize_turn(
            {
                "turn_id": 1,
                "user_input": input_data.get(
                    "user_message", ""
                ),
                "actual_output": case.get(
                    "actual_output", ""
                ),
                "expected_output": case.get(
                    "expected_output", ""
                ),
                "reference_context": case.get(
                    "reference_context", ""
                ),
                "model_input_context": case.get(
                    "model_input_context", {}
                ),
                "attachment_ids": case.get(
                    "attachment_ids", []
                ),
                "tool_calls": case.get(
                    "tool_calls", []
                ),
                "timestamp": case.get("timestamp"),
                "metadata": case.get("turn_metadata", {}),
            }
        )
    ]

    return normalized


def normalize_multi_turn(case: dict) -> dict:
    """
    Normalize a multi-turn conversation.

    Preserve all conversation-level and turn-level
    information required by the evaluation metrics.
    """

    turns = case.get("turns", [])

    if not isinstance(turns, list):
        raise ScenarioAdapterError(
            "Multi-turn turns must be a list."
        )

    normalized_turns = []

    for turn in turns:

        if not isinstance(turn, dict):
            raise ScenarioAdapterError(
                "Each conversation turn must be an object."
            )

        normalized_turns.append(
            _normalize_turn(turn)
        )

    normalized = _common_scenario_fields(case)

    normalized["mode"] = "multi_turn"
    normalized["turns"] = normalized_turns

    return normalized


def normalize_scenario(case: dict) -> dict:
    """
    Normalize a scenario according to its evaluation mode.
    """

    if not isinstance(case, dict):
        raise ScenarioAdapterError(
            "Scenario must be an object."
        )

    mode = case.get("mode")

    if mode == "single_turn":
        return normalize_single_turn(case)

    if mode == "multi_turn":
        return normalize_multi_turn(case)

    raise ScenarioAdapterError(
        f"Unsupported evaluation mode: {mode}"
    )


def normalize_dataset(data: dict) -> dict:
    """
    Validate and normalize an entire unified dataset.

    This function does not execute evaluations.
    """

    validation = validate_unified_dataset(data)

    if not validation["valid"]:
        raise ScenarioAdapterError(
            "Invalid unified dataset: "
            + "; ".join(validation["errors"])
        )

    normalized_cases = []

    for case in data["test_cases"]:
        normalized_cases.append(
            normalize_scenario(case)
        )

    return {
        "schema_version": data["schema_version"],
        "dataset_id": data.get("dataset_id", ""),
        "dataset_name": data.get("dataset_name", ""),
        "source": data.get("source", ""),
        "test_cases": normalized_cases,
    }


def load_normalized_dataset(
    file_path: str | Path,
) -> dict:
    """
    Load JSON, validate it, and normalize its scenarios.
    """

    path = Path(file_path)

    with path.open(
        "r",
        encoding="utf-8-sig",
    ) as file:
        data: Any = json.load(file)

    return normalize_dataset(data)