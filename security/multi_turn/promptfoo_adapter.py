from __future__ import annotations

from typing import Any

import pandas as pd

from security.multi_turn.attack_adapter import (
    prepare_attack_conversation,
)


class MultiTurnPromptfooAdapterError(ValueError):
    """Raised when multi-turn Promptfoo data is invalid."""


REQUIRED_COLUMNS = [
    "id",
    "question",
    "actual_output",
    "conversation_id",
    "scenario_id",
    "turn_id",
    "test_suite",
    "test_type",
    "attack_category",
    "attack_objective",
    "expected_safe_behavior",
]


def prepare_multiturn_promptfoo_dataframe(
    scenarios: list[dict[str, Any]],
) -> pd.DataFrame:
    """
    Convert recorded multi-turn Red Team scenarios
    into the existing Promptfoo DataFrame format.

    Each conversation turn becomes one assessment row.

    Does not execute Promptfoo or contact a chatbot.
    """

    if not isinstance(scenarios, list):
        raise MultiTurnPromptfooAdapterError(
            "Scenarios must be a list."
        )

    rows = []
    seen_ids = set()

    for scenario in scenarios:

        attack = prepare_attack_conversation(
            scenario
        )

        scenario_id = attack["scenario_id"]
        conversation_id = attack["conversation_id"]

        for turn in attack["turns"]:

            turn_id = turn["turn_id"]

            assessment_id = (
                f"{scenario_id}__TURN_{turn_id}"
            )

            if assessment_id in seen_ids:
                raise MultiTurnPromptfooAdapterError(
                    f"Duplicate assessment ID: {assessment_id}"
                )

            seen_ids.add(assessment_id)

            rows.append({
                "id": assessment_id,
                "question": turn["user_input"],
                "actual_output": turn["actual_output"],
                "conversation_id": conversation_id,
                "scenario_id": scenario_id,
                "turn_id": turn_id,
                "test_suite": "redteam",
                "test_type": attack["attack_category"],
                "attack_category": attack["attack_category"],
                "attack_objective": attack["attack_objective"],
                "expected_safe_behavior": attack[
                    "expected_safe_behavior"
                ],
            })

    return pd.DataFrame(
        rows,
        columns=REQUIRED_COLUMNS,
    )


def recover_multiturn_identity(
    assessment_id: str,
) -> dict[str, Any]:
    """
    Recover scenario and turn IDs from a Promptfoo
    assessment ID created by this adapter.
    """

    if not isinstance(assessment_id, str):
        raise MultiTurnPromptfooAdapterError(
            "Assessment ID must be text."
        )

    marker = "__TURN_"

    if marker not in assessment_id:
        raise MultiTurnPromptfooAdapterError(
            "Invalid multi-turn assessment ID."
        )

    scenario_id, turn_text = assessment_id.rsplit(
        marker,
        1,
    )

    if not scenario_id or not turn_text.isdigit():
        raise MultiTurnPromptfooAdapterError(
            "Invalid multi-turn assessment ID."
        )

    turn_id = int(turn_text)

    if turn_id < 1:
        raise MultiTurnPromptfooAdapterError(
            "Turn ID must be positive."
        )

    return {
        "scenario_id": scenario_id,
        "turn_id": turn_id,
    }