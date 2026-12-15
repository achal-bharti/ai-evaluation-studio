from __future__ import annotations

from typing import Any

from providers.copilot_cli import CopilotCLI


from evaluation.multi_turn.metrics.semantic_context_retention import (
    evaluate_semantic_context_retention,
)



class SemanticJudgeAdapterError(RuntimeError):
    """Raised when the semantic judge cannot be initialized."""


class CopilotSemanticJudge:
    """
    Reuse the existing authenticated GitHub Copilot CLI
    for semantic multi-turn evaluation.
    """

    def __init__(self):
        self.client = CopilotCLI()

    def generate(self, prompt: str) -> str:
        """
        Send an evaluation prompt to Copilot CLI.
        """

        if not isinstance(prompt, str) or not prompt.strip():
            raise ValueError(
                "Judge prompt must be a nonempty string."
            )

        return self.client.generate(prompt)

    @property
    def last_usage(self) -> dict[str, Any] | None:
        """
        Return usage information from the most recent
        Copilot CLI request.
        """

        return self.client.last_usage


def run_semantic_context_evaluation(
    conversation: dict[str, Any],
    threshold: float = 0.7,
) -> dict[str, Any]:
    """
    Evaluate context retention using the real
    GitHub Copilot CLI judge.

    One judge request is made for each eligible
    conversation turn after the first turn.
    """

    judge = CopilotSemanticJudge()

    result = evaluate_semantic_context_retention(
        conversation=conversation,
        judge_generate=judge.generate,
        threshold=threshold,
    )

    result["judge_provider"] = "GitHub Copilot CLI"

    result["last_usage"] = judge.last_usage

    return result