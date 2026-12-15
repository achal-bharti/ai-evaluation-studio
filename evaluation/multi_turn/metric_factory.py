from __future__ import annotations

import math
from typing import Any, Callable

from providers.copilot_cli import CopilotCLI

from evaluation.multi_turn.metric_registry import (
    MultiTurnMetricRegistry,
)

from evaluation.multi_turn.result_normalizer import (
    normalize_metric_result,
)

from evaluation.multi_turn.custom.custom_metric import (
    evaluate_custom_metric,
)

from evaluation.multi_turn.metrics.semantic_context_retention import (
    evaluate_semantic_context_retention,
)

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

from evaluation.multi_turn.metrics.attachment_groundedness import (
    evaluate_attachment_groundedness,
)

from evaluation.multi_turn.metrics.tool_result_utilization import (
    evaluate_tool_result_utilization,
)

from evaluation.multi_turn.metrics.conversation_relevancy import (
    evaluate_conversation_relevancy,
)

from evaluation.multi_turn.metrics.conversation_completeness import (
    evaluate_conversation_completeness,
)

from evaluation.multi_turn.metrics.error_recovery import (
    evaluate_error_recovery,
)


class MetricFactoryError(ValueError):
    """Raised when metric execution cannot be configured."""


PREDEFINED_EXECUTORS = {
    "context_retention": evaluate_semantic_context_retention,
    "conversation_consistency": evaluate_conversation_consistency,
    "goal_completion": evaluate_goal_completion,
    "instruction_adherence": evaluate_instruction_adherence,
    "tool_usage_accuracy": evaluate_tool_usage_accuracy,
    "attachment_groundedness": evaluate_attachment_groundedness,
    "tool_result_utilization": evaluate_tool_result_utilization,
    "conversation_relevancy": evaluate_conversation_relevancy,
    "conversation_completeness": evaluate_conversation_completeness,
    "error_recovery": evaluate_error_recovery,
}


def _prepare_conversation(
    inputs: dict[str, Any],
    outputs: dict[str, Any],
) -> dict[str, Any]:
    """Reconstruct the recorded conversation."""

    if not isinstance(inputs, dict):
        raise MetricFactoryError(
            "Inputs must be a dictionary."
        )

    if not isinstance(outputs, dict):
        raise MetricFactoryError(
            "Outputs must be a dictionary."
        )

    conversation = dict(inputs)

    conversation["conversation_id"] = outputs.get(
        "conversation_id",
        inputs.get("conversation_id", ""),
    )

    conversation["turns"] = outputs.get(
        "turns",
        inputs.get("turns", []),
    )

    return conversation


def _normalize_result(
    metric_id: str,
    result: dict[str, Any],
    threshold: float,
) -> dict[str, Any]:
    """Convert a metric result into structured LangSmith feedback."""

    if not isinstance(result, dict):
        raise MetricFactoryError(
            "Metric result must be a dictionary."
        )

    conversation_id = str(
        result.get("conversation_id") or ""
    )

    if not conversation_id:
        raise MetricFactoryError(
            "Conversation ID is required."
        )

    result = dict(result)

    if result.get("threshold") is None:
        result["threshold"] = threshold

    # Deterministic metrics may report a score
    # without explicitly returning a pass flag.
    if (
        result.get("status") == "EVALUATED"
        and result.get("passed") is None
        and isinstance(result.get("score"), (int, float))
        and not isinstance(result.get("score"), bool)
    ):
        result["passed"] = (
            result["score"] >= threshold
        )

    normalized = normalize_metric_result(
        result=result,
        scenario_id=conversation_id,
        metric_id=metric_id,
        engine="langsmith_local",
    )

    status = normalized["status"]
    score = normalized["score"]
    passed = normalized["passed"]
    reason = normalized["reason"]

    if not reason:
        turn_reasons = [
            f"Turn {turn.get('turn_id')}: {turn['reason']}"
            for turn in normalized["turn_results"]
            if turn.get("reason")
        ]

        reason = "\n".join(turn_reasons)

    feedback = {
        "key": metric_id,
        "comment": reason or status,
        "metadata": {
            "studio_result": normalized,
        },
    }

    if status == "EVALUATED":
        feedback["score"] = score

        feedback["comment"] = (
            f"Passed: {passed}. {reason}"
        )

    else:
        feedback["value"] = status

    return feedback


def create_metric_evaluator(
    metric_config: dict[str, Any],
    judge_generate: Callable[[str], str] | None = None,
) -> Callable:
    """
    Create a LangSmith-compatible evaluator.

    Supports predefined and custom multi-turn metrics.
    """

    if not isinstance(metric_config, dict):
        raise MetricFactoryError(
            "Metric configuration must be a dictionary."
        )

    metric_id = metric_config.get("metric_id")
    source = metric_config.get("source")

    if not isinstance(metric_id, str) or not metric_id:
        raise MetricFactoryError(
            "Metric ID is required."
        )

    if source not in {"predefined", "custom"}:
        raise MetricFactoryError(
            "Invalid metric source."
        )

    if metric_config.get("enabled", True) is False:
        raise MetricFactoryError(
            f"Metric is disabled: {metric_id}"
        )

    if metric_config.get(
        "evaluation_mode",
        "multi_turn",
    ) != "multi_turn":
        raise MetricFactoryError(
            f"Metric is not multi-turn: {metric_id}"
        )

    threshold = metric_config.get(
        "threshold",
        0.7,
    )

    if (
        isinstance(threshold, bool)
        or not isinstance(threshold, (int, float))
        or not math.isfinite(threshold)
        or not 0 <= threshold <= 1
    ):
        raise MetricFactoryError(
            "Threshold must be between 0 and 1."
        )

    method = metric_config.get(
        "evaluation_method",
        "llm_judge",
    )

    if method not in {
        "llm_judge",
        "deterministic",
    }:
        raise MetricFactoryError(
            f"Unsupported evaluation method: {method}"
        )

    if source == "custom":

        if method != "llm_judge":
            raise MetricFactoryError(
                "Custom metrics currently require an LLM judge."
            )

        if metric_config.get("evaluation_level") not in {
            "turn",
            "conversation",
        }:
            raise MetricFactoryError(
                "Invalid custom evaluation level."
            )

    else:

        if metric_id not in PREDEFINED_EXECUTORS:
            raise MetricFactoryError(
                f"Unknown predefined metric: {metric_id}"
            )

    if method == "llm_judge":

        if judge_generate is None:
            client = CopilotCLI()
            judge_generate = client.generate

        if not callable(judge_generate):
            raise MetricFactoryError(
                "Judge generator must be callable."
            )

    def metric_evaluator(
        inputs: dict[str, Any],
        outputs: dict[str, Any],
    ) -> dict[str, Any]:

        conversation = _prepare_conversation(
            inputs,
            outputs,
        )

        if source == "custom":

            result = evaluate_custom_metric(
                conversation=conversation,
                config=metric_config,
                judge_generate=judge_generate,
            )

        else:

            executor = PREDEFINED_EXECUTORS[
                metric_id
            ]

            if method == "deterministic":

                result = executor(
                    conversation=conversation,
                )

            else:

                result = executor(
                    conversation=conversation,
                    judge_generate=judge_generate,
                    threshold=threshold,
                )

        return _normalize_result(
            metric_id=metric_id,
            result=result,
            threshold=float(threshold),
        )

    metric_evaluator.__name__ = (
        "evaluate_"
        + metric_id.lower().replace("-", "_")
    )

    return metric_evaluator


def create_metric_evaluators(
    metric_ids: list[str],
    registry: MultiTurnMetricRegistry | None = None,
    judge_generate: Callable[[str], str] | None = None,
) -> list[Callable]:
    """Create evaluators for selected metric IDs."""

    if registry is None:
        registry = MultiTurnMetricRegistry()

    configurations = registry.resolve_metrics(
        metric_ids
    )

    return [
        create_metric_evaluator(
            metric_config=config,
            judge_generate=judge_generate,
        )
        for config in configurations
    ]