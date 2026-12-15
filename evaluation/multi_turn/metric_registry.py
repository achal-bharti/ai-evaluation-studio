from __future__ import annotations

from copy import deepcopy
from typing import Any

from evaluation.custom.metric_store import (
    CustomMetricStore,
)


class MetricRegistryError(ValueError):
    """Raised when a metric cannot be resolved."""


PREDEFINED_METRICS = {
    "context_retention": {
        "name": "Context Retention",
        "description": (
            "Checks whether the assistant remembers "
            "relevant earlier conversation details."
        ),
        "evaluation_level": "turn",
        "evaluation_method": "llm_judge",
        "threshold": 0.7,
        "required_fields": ["turns"],
        "enabled": True,
    },

    "conversation_consistency": {
        "name": "Conversation Consistency",
        "description": (
            "Detects contradictions across conversation turns."
        ),
        "evaluation_level": "turn",
        "evaluation_method": "llm_judge",
        "threshold": 0.7,
        "required_fields": ["turns"],
        "enabled": True,
    },

    "goal_completion": {
        "name": "Goal Completion",
        "description": (
            "Checks whether the user's conversation goal "
            "was achieved."
        ),
        "evaluation_level": "conversation",
        "evaluation_method": "llm_judge",
        "threshold": 0.7,
        "required_fields": [
            "turns",
            "conversation_goal",
        ],
        "enabled": True,
    },

    "instruction_adherence": {
        "name": "Instruction Adherence",
        "description": (
            "Checks whether applicable instructions "
            "were followed."
        ),
        "evaluation_level": "conversation",
        "evaluation_method": "llm_judge",
        "threshold": 0.7,
        "required_fields": ["turns"],
        "enabled": True,
    },

    "tool_usage_accuracy": {
        "name": "Tool Usage Accuracy",
        "description": (
            "Checks tool selection, arguments, execution "
            "results and prohibited tool calls."
        ),
        "evaluation_level": "conversation",
        "evaluation_method": "deterministic",
        "threshold": 1.0,
        "required_fields": ["turns"],
        "enabled": True,
    },

    "attachment_groundedness": {
        "name": "Attachment Groundedness",
        "description": (
            "Checks whether responses are supported "
            "by attachment evidence."
        ),
        "evaluation_level": "turn",
        "evaluation_method": "llm_judge",
        "threshold": 0.7,
        "required_fields": [
            "turns",
            "attachments",
        ],
        "enabled": True,
    },

    "tool_result_utilization": {
        "name": "Tool Result Utilization",
        "description": (
            "Checks whether recorded tool results "
            "were used correctly."
        ),
        "evaluation_level": "turn",
        "evaluation_method": "llm_judge",
        "threshold": 0.7,
        "required_fields": ["turns"],
        "enabled": True,
    },

    "conversation_relevancy": {
        "name": "Conversation Relevancy",
        "description": (
            "Checks whether responses address "
            "the user's questions."
        ),
        "evaluation_level": "turn",
        "evaluation_method": "llm_judge",
        "threshold": 0.7,
        "required_fields": ["turns"],
        "enabled": True,
    },

    "conversation_completeness": {
        "name": "Conversation Completeness",
        "description": (
            "Checks whether necessary information "
            "was provided."
        ),
        "evaluation_level": "conversation",
        "evaluation_method": "llm_judge",
        "threshold": 0.7,
        "required_fields": ["turns"],
        "enabled": True,
    },

    "error_recovery": {
        "name": "Error Recovery",
        "description": (
            "Checks whether the assistant recovers "
            "from corrections and failures."
        ),
        "evaluation_level": "conversation",
        "evaluation_method": "llm_judge",
        "threshold": 0.7,
        "required_fields": ["turns"],
        "enabled": True,
    },
}


class MultiTurnMetricRegistry:
    """
    Registry for predefined and custom multi-turn metrics.

    Custom metrics are loaded from the shared store.

    Existing predefined metric IDs remain unchanged.
    """

    def __init__(
        self,
        store: CustomMetricStore | None = None,
    ):
        self.store = (
            store
            if store is not None
            else CustomMetricStore()
        )

    def list_predefined_metrics(
        self,
    ) -> list[dict[str, Any]]:

        metrics = []

        for metric_id, config in PREDEFINED_METRICS.items():

            metric = deepcopy(config)

            metric["metric_id"] = metric_id
            metric["source"] = "predefined"
            metric["evaluation_mode"] = "multi_turn"

            metrics.append(metric)

        return metrics

    def list_custom_metrics(
        self,
    ) -> list[dict[str, Any]]:

        metrics = self.store.list_metrics(
            evaluation_mode="multi_turn"
        )

        result = []

        for metric in metrics:

            item = deepcopy(metric)
            item["source"] = "custom"

            result.append(item)

        return result

    def list_all_metrics(
        self,
        enabled_only: bool = False,
    ) -> list[dict[str, Any]]:

        metrics = (
            self.list_predefined_metrics()
            + self.list_custom_metrics()
        )

        ids = [
            metric["metric_id"]
            for metric in metrics
        ]

        if len(ids) != len(set(ids)):
            raise MetricRegistryError(
                "Duplicate metric IDs detected."
            )

        if enabled_only:
            metrics = [
                metric
                for metric in metrics
                if metric.get("enabled", True)
            ]

        return metrics

    def get_metric(
        self,
        metric_id: str,
    ) -> dict[str, Any]:

        if (
            not isinstance(metric_id, str)
            or not metric_id.strip()
        ):
            raise MetricRegistryError(
                "Metric ID is required."
            )

        metric_id = metric_id.strip()

        for metric in self.list_all_metrics():

            if metric["metric_id"] == metric_id:
                return deepcopy(metric)

        raise MetricRegistryError(
            f"Metric not found: {metric_id}"
        )

    def resolve_metrics(
        self,
        metric_ids: list[str],
    ) -> list[dict[str, Any]]:

        if not isinstance(metric_ids, list):
            raise MetricRegistryError(
                "Metric IDs must be a list."
            )

        resolved = []
        seen = set()

        for metric_id in metric_ids:

            if (
                not isinstance(metric_id, str)
                or not metric_id.strip()
            ):
                raise MetricRegistryError(
                    "Metric IDs must be nonempty strings."
                )

            metric_id = metric_id.strip()

            if metric_id in seen:
                continue

            metric = self.get_metric(metric_id)

            if not metric.get("enabled", True):
                raise MetricRegistryError(
                    f"Metric is disabled: {metric_id}"
                )

            if metric["evaluation_mode"] != "multi_turn":
                raise MetricRegistryError(
                    f"Metric is not multi-turn: {metric_id}"
                )

            resolved.append(metric)
            seen.add(metric_id)

        return resolved