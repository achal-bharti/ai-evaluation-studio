from __future__ import annotations

from typing import Any


class LangSmithAdapterError(ValueError):
    """Raised when multi-turn data cannot be adapted."""


def prepare_langsmith_conversation(
    scenario: dict[str, Any],
) -> dict[str, Any]:
    """
    Convert a normalized multi-turn scenario into
    a complete conversation evaluation payload.

    Preserves:
    - Conversation history
    - User inputs and chatbot responses
    - Expected outputs
    - Model-visible context
    - Authoritative reference context
    - Attachments and extracted evidence
    - Tool calls and results
    - Instructions
    - Expected tool behavior
    - Recovery events
    - Evaluation configuration

    This function does not call LangSmith.
    """

    if not isinstance(scenario, dict):
        raise LangSmithAdapterError(
            "Scenario must be a dictionary."
        )

    if scenario.get("mode") != "multi_turn":
        raise LangSmithAdapterError(
            "Only multi-turn scenarios are supported."
        )

    conversation_id = str(
        scenario.get("id") or ""
    ).strip()

    if not conversation_id:
        raise LangSmithAdapterError(
            "Conversation ID is required."
        )

    turns = scenario.get("turns", [])

    if not isinstance(turns, list) or not turns:
        raise LangSmithAdapterError(
            "Conversation must contain turns."
        )

    messages = []
    evaluation_turns = []
    previous_turn_id = 0

    # ------------------------------------------
    # NORMALIZE CONVERSATION TURNS
    # ------------------------------------------

    for turn in turns:

        if not isinstance(turn, dict):
            raise LangSmithAdapterError(
                "Each turn must be a dictionary."
            )

        turn_id = turn.get("turn_id")

        if (
            type(turn_id) is not int
            or turn_id <= previous_turn_id
        ):
            raise LangSmithAdapterError(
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
            raise LangSmithAdapterError(
                f"Turn {turn_id}: Missing user input."
            )

        if not actual_output:
            raise LangSmithAdapterError(
                f"Turn {turn_id}: Missing chatbot response."
            )

        # --------------------------------------
        # CONVERSATION MESSAGE HISTORY
        # --------------------------------------

        messages.append({
            "role": "user",
            "content": user_input,
            "turn_id": turn_id,
        })

        messages.append({
            "role": "assistant",
            "content": actual_output,
            "turn_id": turn_id,
        })

        # --------------------------------------
        # COMPLETE EVALUATION TURN
        # --------------------------------------

        evaluation_turns.append({
            "turn_id": turn_id,

            "user_input": user_input,

            "actual_output": actual_output,

            "expected_output": turn.get(
                "expected_output", ""
            ),

            "reference_context": turn.get(
                "reference_context", ""
            ),

            "model_input_context": turn.get(
                "model_input_context", {}
            ),

            "attachment_ids": turn.get(
                "attachment_ids", []
            ),

            "tool_calls": turn.get(
                "tool_calls", []
            ),

            "timestamp": turn.get(
                "timestamp"
            ),

            "metadata": turn.get(
                "metadata", {}
            ),
        })

    # ------------------------------------------
    # COMPLETE CONVERSATION PAYLOAD
    # ------------------------------------------

    return {
        "conversation_id": conversation_id,

        "test_suite": scenario.get(
            "test_suite", "quality"
        ),

        "test_type": scenario.get(
            "test_type", ""
        ),

        "test_category": scenario.get(
            "test_category", ""
        ),

        "conversation_goal": scenario.get(
            "conversation_goal", ""
        ),

        # Full chronological conversation
        "messages": messages,

        "turns": evaluation_turns,

        "total_turns": len(evaluation_turns),

        # Instructions applicable to the conversation
        "instructions": scenario.get(
            "instructions", []
        ),

        # Expected agent/tool behavior
        "expected_tool_calls": scenario.get(
            "expected_tool_calls", []
        ),

        "prohibited_tools": scenario.get(
            "prohibited_tools", []
        ),

        # Completeness evaluation
        "expected_information": scenario.get(
            "expected_information", []
        ),

        # Authoritative evaluation evidence
        "reference_context": scenario.get(
            "reference_context", ""
        ),

        # Error recovery evaluation
        "recovery_events": scenario.get(
            "recovery_events", []
        ),

        # Attachment evidence
        "attachments": scenario.get(
            "attachments", []
        ),

        # Evaluation configuration
        "evaluation_plan": scenario.get(
            "evaluation_plan", {}
        ),

        "tags": scenario.get(
            "tags", []
        ),

        "metadata": scenario.get(
            "metadata", {}
        ),
    }


def prepare_langsmith_jobs(
    jobs: list[dict[str, Any]],
) -> list[dict[str, Any]]:
    """
    Prepare multi-turn evaluation jobs produced
    by the Evaluation Router.

    This function prepares data only.
    It does not execute evaluations.
    """

    if not isinstance(jobs, list):
        raise LangSmithAdapterError(
            "Jobs must be a list."
        )

    prepared_jobs = []

    for job in jobs:

        if not isinstance(job, dict):
            raise LangSmithAdapterError(
                "Each job must be a dictionary."
            )

        if job.get("engine") != "langsmith":
            continue

        scenario = job.get("scenario", {})

        conversation = prepare_langsmith_conversation(
            scenario
        )

        checks = job.get("checks", [])

        if not isinstance(checks, list):
            raise LangSmithAdapterError(
                "Job checks must be a list."
            )

        prepared_jobs.append({
            "job_id": job.get("job_id"),

            "scenario_id": job.get(
                "scenario_id"
            ),

            "engine": "langsmith",

            "checks": list(checks),

            "conversation": conversation,

            "status": "PENDING",
        })

    return prepared_jobs