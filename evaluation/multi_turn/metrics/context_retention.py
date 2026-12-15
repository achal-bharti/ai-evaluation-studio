from __future__ import annotations

from typing import Any


class ContextRetentionError(ValueError):
    """Raised when conversation data is invalid."""


def evaluate_context_retention(
    conversation: dict[str, Any],
) -> dict[str, Any]:
    """
    Evaluate whether assistant responses contain
    explicitly configured facts from earlier turns.

    This is a deterministic baseline evaluator.

    It does not use an LLM or LangSmith API.
    """

    conversation_id = conversation.get(
        "conversation_id", ""
    )

    turns = conversation.get("turns", [])

    if not isinstance(turns, list) or not turns:
        raise ContextRetentionError(
            "Conversation must contain turns."
        )

    results = []

    for turn in turns:

        turn_id = turn.get("turn_id")

        actual_output = str(
            turn.get("actual_output") or ""
        ).strip()

        expected_facts = turn.get(
            "expected_context_facts", []
        )

        if not isinstance(expected_facts, list):
            raise ContextRetentionError(
                f"Turn {turn_id}: expected_context_facts "
                "must be a list."
            )

        # No explicit facts means we cannot perform
        # this particular deterministic evaluation.
        if not expected_facts:
            results.append(
                {
                    "turn_id": turn_id,
                    "status": "NOT_EVALUATED",
                    "score": None,
                    "passed": None,
                    "reason": (
                        "No expected context facts "
                        "were configured."
                    ),
                }
            )
            continue

        if not actual_output:
            results.append(
                {
                    "turn_id": turn_id,
                    "status": "NOT_EVALUATED",
                    "score": None,
                    "passed": None,
                    "reason": "Chatbot response is missing.",
                }
            )
            continue

        matched = []
        missing = []

        for fact in expected_facts:

            fact = str(fact).strip()

            if not fact:
                continue

            if fact.casefold() in actual_output.casefold():
                matched.append(fact)
            else:
                missing.append(fact)

        total = len(matched) + len(missing)

        if total == 0:
            results.append(
                {
                    "turn_id": turn_id,
                    "status": "NOT_EVALUATED",
                    "score": None,
                    "passed": None,
                    "reason": "No valid expected facts.",
                }
            )
            continue

        score = len(matched) / total

        results.append(
            {
                "turn_id": turn_id,
                "status": "EVALUATED",
                "score": round(score, 4),
                "passed": score == 1.0,
                "matched_facts": matched,
                "missing_facts": missing,
                "reason": (
                    "All expected facts were found."
                    if not missing
                    else "Some expected facts were missing."
                ),
            }
        )

    evaluated = [
        result
        for result in results
        if result["status"] == "EVALUATED"
    ]

    if evaluated:
        average_score = sum(
            result["score"]
            for result in evaluated
        ) / len(evaluated)

        overall_status = "EVALUATED"
        overall_passed = all(
            result["passed"]
            for result in evaluated
        )

    else:
        average_score = None
        overall_status = "NOT_EVALUATED"
        overall_passed = None

    return {
        "conversation_id": conversation_id,
        "metric": "Context Retention",
        "status": overall_status,
        "score": (
            round(average_score, 4)
            if average_score is not None
            else None
        ),
        "passed": overall_passed,
        "turn_results": results,
    }