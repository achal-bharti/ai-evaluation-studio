from __future__ import annotations

from copy import deepcopy
from typing import Any

from evaluation.custom.metric_store import (
    CustomMetricStore,
)


class CustomMetricRegistryError(ValueError):
    """Raised when a custom metric cannot be resolved."""


VALID_MODES = {
    "single_turn",
    "multi_turn",
}


class CustomMetricRegistry:
    """
    Shared registry for single-turn and multi-turn
    custom evaluation metrics.

    This registry does not execute evaluations.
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

    def list_metrics(
        self,
        evaluation_mode: str | None = None,
        enabled_only: bool = False,
    ) -> list[dict[str, Any]]:
        """List saved custom metrics."""

        if evaluation_mode not in VALID_MODES | {None}:
            raise CustomMetricRegistryError(
                "Invalid evaluation mode."
            )

        metrics = self.store.list_metrics(
            evaluation_mode=evaluation_mode
        )

        if enabled_only:
            metrics = [
                metric
                for metric in metrics
                if metric.get("enabled", True)
            ]

        result = []

        for metric in metrics:
            item = deepcopy(metric)
            item["source"] = "custom"
            result.append(item)

        return result

    def get_metric(
        self,
        metric_id: str,
    ) -> dict[str, Any]:
        """Retrieve a custom metric by ID."""

        if (
            not isinstance(metric_id, str)
            or not metric_id.strip()
        ):
            raise CustomMetricRegistryError(
                "Metric ID is required."
            )

        metric = self.store.get_metric(
            metric_id.strip()
        )

        if metric is None:
            raise CustomMetricRegistryError(
                f"Custom metric not found: {metric_id}"
            )

        result = deepcopy(metric)
        result["source"] = "custom"

        return result

    def resolve_metrics(
        self,
        metric_ids: list[str],
        evaluation_mode: str,
    ) -> list[dict[str, Any]]:
        """
        Resolve selected custom metrics.

        Reject disabled metrics and incorrect modes.
        Remove duplicate selections.
        """

        if evaluation_mode not in VALID_MODES:
            raise CustomMetricRegistryError(
                "Invalid evaluation mode."
            )

        if not isinstance(metric_ids, list):
            raise CustomMetricRegistryError(
                "Metric IDs must be a list."
            )

        resolved = []
        seen = set()

        for metric_id in metric_ids:

            if (
                not isinstance(metric_id, str)
                or not metric_id.strip()
            ):
                raise CustomMetricRegistryError(
                    "Metric IDs must be nonempty strings."
                )

            metric_id = metric_id.strip()

            if metric_id in seen:
                continue

            metric = self.get_metric(metric_id)

            if metric["evaluation_mode"] != evaluation_mode:
                raise CustomMetricRegistryError(
                    f"Metric '{metric_id}' belongs to "
                    f"{metric['evaluation_mode']}, "
                    f"not {evaluation_mode}."
                )

            if not metric.get("enabled", True):
                raise CustomMetricRegistryError(
                    f"Metric is disabled: {metric_id}"
                )

            resolved.append(metric)
            seen.add(metric_id)

        return resolved

    def list_metric_options(
        self,
        evaluation_mode: str,
    ) -> list[dict[str, str]]:
        """Return enabled metric options for Streamlit."""

        if evaluation_mode not in VALID_MODES:
            raise CustomMetricRegistryError(
                "Invalid evaluation mode."
            )

        metrics = self.list_metrics(
            evaluation_mode=evaluation_mode,
            enabled_only=True,
        )

        return [
            {
                "metric_id": metric["metric_id"],
                "name": metric["name"],
                "description": metric["description"],
                "evaluation_mode": metric["evaluation_mode"],
                "evaluation_level": metric["evaluation_level"],
            }
            for metric in metrics
        ]