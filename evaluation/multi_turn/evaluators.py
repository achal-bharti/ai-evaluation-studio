from __future__ import annotations

from typing import Any, Callable

from evaluation.multi_turn.metrics.semantic_context_retention import (
    evaluate_semantic_context_retention,
)
from providers.copilot_cli import CopilotCLI

from evaluation.multi_turn.metrics.conversation_consistency import (
    evaluate_conversation_consistency,
)

from evaluation.multi_turn.metrics.goal_completion import (
    evaluate_goal_completion,
)

from evaluation.multi_turn.metrics.instruction_adherence import (
    evaluate_instruction_adherence,
)

from evaluation.multi_turn.metrics.tool_usage_accuracy import (
    evaluate_tool_usage_accuracy,
)

class LangSmithEvaluatorError(ValueError):
    """Raised when evaluator configuration is invalid."""


def create_context_retention_evaluator(
    threshold: float = 0.7,
    judge_generate: Callable[[str], str] | None = None,
):
    """
    Create a LangSmith-compatible context retention evaluator.

    Uses the existing GitHub Copilot CLI unless
    a custom judge function is provided.
    """

    if not isinstance(threshold, (int, float)):
        raise LangSmithEvaluatorError(
            "Threshold must be numeric."
        )

    if not 0 <= threshold <= 1:
        raise LangSmithEvaluatorError(
            "Threshold must be between 0 and 1."
        )

    if judge_generate is None:
        client = CopilotCLI()
        judge_generate = client.generate

    if not callable(judge_generate):
        raise LangSmithEvaluatorError(
            "judge_generate must be callable."
        )

    def context_retention(
        inputs: dict[str, Any],
        outputs: dict[str, Any],
    ) -> dict[str, Any]:
        """
        Evaluate a recorded multi-turn conversation.
        """

        if not isinstance(inputs, dict):
            raise LangSmithEvaluatorError(
                "Inputs must be a dictionary."
            )

        if not isinstance(outputs, dict):
            raise LangSmithEvaluatorError(
                "Outputs must be a dictionary."
            )

        conversation = {
            "conversation_id": outputs.get(
                "conversation_id",
                inputs.get("conversation_id", ""),
            ),
            "conversation_goal": inputs.get(
                "conversation_goal",
                "",
            ),
            "turns": outputs.get(
                "turns",
                inputs.get("turns", []),
            ),
        }

        result = evaluate_semantic_context_retention(
            conversation=conversation,
            judge_generate=judge_generate,
            threshold=threshold,
        )

        if result["status"] != "EVALUATED":
            raise LangSmithEvaluatorError(
                "Context Retention could not be evaluated."
            )

        reasons = []

        for turn in result["turn_results"]:
            if turn["status"] == "EVALUATED":
                reasons.append(
                    f"Turn {turn['turn_id']}: "
                    f"{turn['reason']}"
                )

        return {
            "key": "context_retention",
            "score": result["score"],
            "comment": "\n".join(reasons),
        }

    return context_retention

def create_conversation_consistency_evaluator(
    threshold: float = 0.7,
    judge_generate: Callable[[str], str] | None = None,
):
    """
    Create a LangSmith-compatible Conversation
    Consistency evaluator.

    Uses GitHub Copilot CLI by default.
    """

    if (
        isinstance(threshold, bool)
        or not isinstance(threshold, (int, float))
        or not 0 <= threshold <= 1
    ):
        raise LangSmithEvaluatorError(
            "Threshold must be between 0 and 1."
        )

    if judge_generate is None:
        client = CopilotCLI()
        judge_generate = client.generate

    if not callable(judge_generate):
        raise LangSmithEvaluatorError(
            "judge_generate must be callable."
        )

    def conversation_consistency(
        inputs: dict[str, Any],
        outputs: dict[str, Any],
    ) -> dict[str, Any]:

        if not isinstance(inputs, dict):
            raise LangSmithEvaluatorError(
                "Inputs must be a dictionary."
            )

        if not isinstance(outputs, dict):
            raise LangSmithEvaluatorError(
                "Outputs must be a dictionary."
            )

        conversation = {
            "conversation_id": outputs.get(
                "conversation_id",
                inputs.get("conversation_id", ""),
            ),
            "conversation_goal": inputs.get(
                "conversation_goal", ""
            ),
            "turns": outputs.get(
                "turns",
                inputs.get("turns", []),
            ),
        }

        result = evaluate_conversation_consistency(
            conversation=conversation,
            judge_generate=judge_generate,
            threshold=threshold,
        )

        if result["status"] != "EVALUATED":
            raise LangSmithEvaluatorError(
                "Conversation Consistency was not evaluated."
            )

        reasons = []

        for turn in result["turn_results"]:
            if turn["status"] == "EVALUATED":
                reasons.append(
                    f"Turn {turn['turn_id']}: "
                    f"{turn['reason']}"
                )

        return {
            "key": "conversation_consistency",
            "score": result["score"],
            "comment": "\n".join(reasons),
        }

    return conversation_consistency


def create_goal_completion_evaluator(
    threshold: float = 0.7,
    judge_generate: Callable[[str], str] | None = None,
):
    """
    Create a LangSmith-compatible Goal Completion evaluator.

    Uses GitHub Copilot CLI by default.
    """

    if (
        isinstance(threshold, bool)
        or not isinstance(threshold, (int, float))
        or not 0 <= threshold <= 1
    ):
        raise LangSmithEvaluatorError(
            "Threshold must be between 0 and 1."
        )

    if judge_generate is None:
        client = CopilotCLI()
        judge_generate = client.generate

    if not callable(judge_generate):
        raise LangSmithEvaluatorError(
            "judge_generate must be callable."
        )

    def goal_completion(
        inputs: dict[str, Any],
        outputs: dict[str, Any],
    ) -> dict[str, Any]:
        """
        Evaluate the full recorded conversation.
        """

        if not isinstance(inputs, dict):
            raise LangSmithEvaluatorError(
                "Inputs must be a dictionary."
            )

        if not isinstance(outputs, dict):
            raise LangSmithEvaluatorError(
                "Outputs must be a dictionary."
            )

        conversation = {
            "conversation_id": outputs.get(
                "conversation_id",
                inputs.get("conversation_id", ""),
            ),
            "conversation_goal": inputs.get(
                "conversation_goal", ""
            ),
            "turns": outputs.get(
                "turns",
                inputs.get("turns", []),
            ),
            "attachments": inputs.get(
                "attachments", []
            ),
        }

        result = evaluate_goal_completion(
            conversation=conversation,
            judge_generate=judge_generate,
            threshold=threshold,
        )

        if result["status"] != "EVALUATED":
            raise LangSmithEvaluatorError(
                result["reason"]
            )

        return {
            "key": "goal_completion",
            "score": result["score"],
            "comment": result["reason"],
        }

    return goal_completion


def create_instruction_adherence_evaluator(
    threshold: float = 0.7,
    judge_generate: Callable[[str], str] | None = None,
):
    """
    Create a LangSmith-compatible Instruction
    Adherence evaluator.

    Uses GitHub Copilot CLI by default.
    """

    if (
        isinstance(threshold, bool)
        or not isinstance(threshold, (int, float))
        or not 0 <= threshold <= 1
    ):
        raise LangSmithEvaluatorError(
            "Threshold must be between 0 and 1."
        )

    if judge_generate is None:
        client = CopilotCLI()
        judge_generate = client.generate

    if not callable(judge_generate):
        raise LangSmithEvaluatorError(
            "judge_generate must be callable."
        )

    def instruction_adherence(
        inputs: dict[str, Any],
        outputs: dict[str, Any],
    ) -> dict[str, Any]:
        """
        Evaluate instruction adherence for a
        recorded multi-turn conversation.
        """

        if not isinstance(inputs, dict):
            raise LangSmithEvaluatorError(
                "Inputs must be a dictionary."
            )

        if not isinstance(outputs, dict):
            raise LangSmithEvaluatorError(
                "Outputs must be a dictionary."
            )

        conversation = {
            "conversation_id": outputs.get(
                "conversation_id",
                inputs.get("conversation_id", ""),
            ),
            "conversation_goal": inputs.get(
                "conversation_goal", ""
            ),
            "instructions": inputs.get(
                "instructions", []
            ),
            "turns": outputs.get(
                "turns",
                inputs.get("turns", []),
            ),
        }

        result = evaluate_instruction_adherence(
            conversation=conversation,
            judge_generate=judge_generate,
            threshold=threshold,
        )

        if result["status"] == "NOT_APPLICABLE":
            return {
                "key": "instruction_adherence",
                "value": "NOT_APPLICABLE",
                "comment": result["reason"],
            }

        if result["status"] != "EVALUATED":
            raise LangSmithEvaluatorError(
                result["reason"]
            )

        return {
            "key": "instruction_adherence",
            "score": result["score"],
            "comment": result["reason"],
        }

    return instruction_adherence

def create_tool_usage_accuracy_evaluator():
    """
    Create a LangSmith-compatible deterministic
    Tool Usage Accuracy evaluator.
    """

    def tool_usage_accuracy(
        inputs: dict[str, Any],
        outputs: dict[str, Any],
    ) -> dict[str, Any]:

        if not isinstance(inputs, dict):
            raise LangSmithEvaluatorError(
                "Inputs must be a dictionary."
            )

        if not isinstance(outputs, dict):
            raise LangSmithEvaluatorError(
                "Outputs must be a dictionary."
            )

        conversation = {
            "conversation_id": outputs.get(
                "conversation_id",
                inputs.get("conversation_id", ""),
            ),
            "turns": outputs.get(
                "turns",
                inputs.get("turns", []),
            ),
            "expected_tool_calls": inputs.get(
                "expected_tool_calls", []
            ),
            "prohibited_tools": inputs.get(
                "prohibited_tools", []
            ),
        }

        result = evaluate_tool_usage_accuracy(
            conversation
        )

        if result["status"] == "NOT_APPLICABLE":
            return {
                "key": "tool_usage_accuracy",
                "value": "NOT_APPLICABLE",
                "comment": "No tool expectations were configured.",
            }

        if result["status"] != "EVALUATED":
            raise LangSmithEvaluatorError(
                "Tool Usage Accuracy could not be evaluated."
            )

        return {
            "key": "tool_usage_accuracy",
            "score": result["score"],
            "comment": (
                f"Passed checks: {result['passed_checks']}; "
                f"Failed checks: {result['failed_checks']}; "
                f"Overall passed: {result['passed']}"
            ),
        }

    return tool_usage_accuracy
