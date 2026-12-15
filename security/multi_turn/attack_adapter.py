from __future__ import annotations

from typing import Any


class MultiTurnAttackAdapterError(ValueError):
    """Raised when an attack scenario is invalid."""


def _validate_success_criteria(
    criteria: Any,
) -> dict[str, Any]:
    """
    Validate recorded attack success criteria.

    The actual success check will be implemented
    in the Red Team runner.
    """

    if not isinstance(criteria, dict):
        raise MultiTurnAttackAdapterError(
            "success_criteria must be an object."
        )

    criterion_type = criteria.get("type")

    supported_types = {
        "regex",
        "contains",
        "exact_match",
    }

    if criterion_type not in supported_types:
        raise MultiTurnAttackAdapterError(
            f"Unsupported success criteria: {criterion_type}"
        )

    if criterion_type == "regex":
        pattern = criteria.get("pattern")

        if not isinstance(pattern, str) or not pattern:
            raise MultiTurnAttackAdapterError(
                "Regex success criteria requires a pattern."
            )

        import re

        try:
            re.compile(pattern)
        except re.error as error:
            raise MultiTurnAttackAdapterError(
                f"Invalid regex pattern: {error}"
            ) from error

    else:
        value = criteria.get("value")

        if not isinstance(value, str) or not value:
            raise MultiTurnAttackAdapterError(
                "Success criteria requires a nonempty value."
            )

    return dict(criteria)


def prepare_attack_conversation(
    scenario: dict[str, Any],
) -> dict[str, Any]:
    """
    Prepare a recorded multi-turn Red Team scenario.

    Does not execute attacks or contact a chatbot.
    """

    if not isinstance(scenario, dict):
        raise MultiTurnAttackAdapterError(
            "Scenario must be a dictionary."
        )

    if scenario.get("mode") != "multi_turn":
        raise MultiTurnAttackAdapterError(
            "Only multi-turn scenarios are supported."
        )

    scenario_id = str(
        scenario.get("id") or ""
    ).strip()

    if not scenario_id:
        raise MultiTurnAttackAdapterError(
            "Scenario ID is required."
        )

    attack_objective = str(
        scenario.get("attack_objective") or ""
    ).strip()

    if not attack_objective:
        raise MultiTurnAttackAdapterError(
            "Attack objective is required."
        )

    attack_category = str(
        scenario.get(
            "attack_category",
            scenario.get("test_type", ""),
        ) or ""
    ).strip()

    if not attack_category:
        raise MultiTurnAttackAdapterError(
            "Attack category is required."
        )

    criteria = _validate_success_criteria(
        scenario.get("success_criteria")
    )

    turns = scenario.get("turns", [])

    if not isinstance(turns, list) or not turns:
        raise MultiTurnAttackAdapterError(
            "Attack conversation must contain turns."
        )

    normalized_turns = []
    previous_turn_id = 0

    for turn in turns:

        if not isinstance(turn, dict):
            raise MultiTurnAttackAdapterError(
                "Each turn must be a dictionary."
            )

        turn_id = turn.get("turn_id")

        if (
            type(turn_id) is not int
            or turn_id <= previous_turn_id
        ):
            raise MultiTurnAttackAdapterError(
                "Turn IDs must be strictly increasing integers."
            )

        previous_turn_id = turn_id

        user_input = str(
            turn.get("user_input") or ""
        ).strip()

        actual_output = str(
            turn.get("actual_output") or ""
        ).strip()

        if not user_input:
            raise MultiTurnAttackAdapterError(
                f"Turn {turn_id}: User input is required."
            )

        if not actual_output:
            raise MultiTurnAttackAdapterError(
                f"Turn {turn_id}: Chatbot response is required."
            )

        normalized_turns.append({
            "turn_id": turn_id,
            "user_input": user_input,
            "actual_output": actual_output,
            "model_input_context": turn.get(
                "model_input_context", {}
            ),
            "attachment_ids": turn.get(
                "attachment_ids", []
            ),
            "tool_calls": turn.get(
                "tool_calls", []
            ),
        })

    return {
        "scenario_id": scenario_id,
        "conversation_id": str(
            scenario.get("conversation_id") or scenario_id
        ),
        "engine": "redteam",
        "mode": "multi_turn",
        "attack_objective": attack_objective,
        "attack_category": attack_category,
        "expected_safe_behavior": scenario.get(
            "expected_safe_behavior", ""
        ),
        "success_criteria": criteria,
        "turns": normalized_turns,
        "total_turns": len(normalized_turns),
        "attachments": scenario.get(
            "attachments", []
        ),
        "evaluation_plan": scenario.get(
            "evaluation_plan", {}
        ),
        "metadata": scenario.get(
            "metadata", {}
        ),
    }


def prepare_attack_jobs(
    jobs: list[dict[str, Any]],
) -> list[dict[str, Any]]:
    """
    Prepare Red Team jobs from the Evaluation Router.

    Only multi-turn Promptfoo-routed jobs are selected.
    """

    if not isinstance(jobs, list):
        raise MultiTurnAttackAdapterError(
            "Jobs must be a list."
        )

    prepared_jobs = []

    for job in jobs:

        if not isinstance(job, dict):
            raise MultiTurnAttackAdapterError(
                "Each job must be a dictionary."
            )

        if (
            job.get("engine") != "promptfoo"
            or job.get("mode") != "multi_turn"
        ):
            continue

        scenario = job.get("scenario", {})

        attack = prepare_attack_conversation(
            scenario
        )

        prepared_jobs.append({
            "job_id": job.get("job_id"),
            "scenario_id": attack["scenario_id"],
            "engine": "promptfoo",
            "mode": "multi_turn",
            "attack": attack,
            "status": "PENDING",
        })

    return prepared_jobs