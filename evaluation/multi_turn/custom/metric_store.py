from __future__ import annotations

import json
import os
import tempfile
import uuid
from copy import deepcopy
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from evaluation.multi_turn.custom.metric_validator import (
    validate_metric_config,
)


PROJECT_ROOT = Path(__file__).resolve().parents[3]

DEFAULT_STORE_PATH = (
    PROJECT_ROOT / "data" / "custom_multiturn_metrics.json"
)


class MetricStoreError(RuntimeError):
    """Raised when custom metric storage fails."""


def _timestamp() -> str:
    return datetime.now(timezone.utc).isoformat()


class CustomMetricStore:
    """
    JSON-backed storage for user-defined multi-turn metrics.

    Supports:
    - Save
    - Load
    - Update
    - Duplicate
    - Enable / disable
    - Delete
    """

    def __init__(
        self,
        file_path: str | Path | None = None,
    ):
        self.file_path = Path(
            file_path or DEFAULT_STORE_PATH
        )

        self.file_path.parent.mkdir(
            parents=True,
            exist_ok=True,
        )

    def list_metrics(self) -> list[dict[str, Any]]:
        """Return all saved custom metrics."""

        if not self.file_path.exists():
            return []

        try:
            with self.file_path.open(
                "r",
                encoding="utf-8",
            ) as file:
                data = json.load(file)

        except (OSError, json.JSONDecodeError) as exc:
            raise MetricStoreError(
                f"Unable to read custom metrics: {exc}"
            ) from exc

        if not isinstance(data, list):
            raise MetricStoreError(
                "Custom metric storage must contain a JSON list."
            )

        metrics = []
        seen_ids = set()

        for item in data:
            if not isinstance(item, dict):
                raise MetricStoreError(
                    "Stored metric must be an object."
                )

            metric_id = item.get("metric_id")

            if not metric_id or metric_id in seen_ids:
                raise MetricStoreError(
                    "Stored metrics contain missing or duplicate IDs."
                )

            seen_ids.add(metric_id)

            try:
                normalized = validate_metric_config(item)
            except ValueError as exc:
                raise MetricStoreError(
                    f"Invalid stored metric {metric_id}: {exc}"
                ) from exc

            normalized["created_at"] = item.get(
                "created_at"
            )

            normalized["updated_at"] = item.get(
                "updated_at"
            )

            metrics.append(normalized)

        return metrics

    def get_metric(
        self,
        metric_id: str,
    ) -> dict[str, Any] | None:
        """Find a saved metric by ID."""

        for metric in self.list_metrics():
            if metric["metric_id"] == metric_id:
                return deepcopy(metric)

        return None

    def _write_metrics(
        self,
        metrics: list[dict[str, Any]],
    ) -> None:
        """
        Write metrics using an atomic file replacement.

        This avoids partially written JSON files.
        """

        temporary_path = None

        try:
            with tempfile.NamedTemporaryFile(
                mode="w",
                encoding="utf-8",
                suffix=".tmp",
                prefix="custom_metrics_",
                dir=self.file_path.parent,
                delete=False,
            ) as temporary_file:

                temporary_path = Path(
                    temporary_file.name
                )

                json.dump(
                    metrics,
                    temporary_file,
                    indent=2,
                    ensure_ascii=False,
                )

                temporary_file.flush()
                os.fsync(temporary_file.fileno())

            os.replace(
                temporary_path,
                self.file_path,
            )

        except OSError as exc:
            raise MetricStoreError(
                f"Unable to save custom metrics: {exc}"
            ) from exc

        finally:
            if (
                temporary_path is not None
                and temporary_path.exists()
            ):
                temporary_path.unlink()

    def save_metric(
        self,
        config: dict[str, Any],
    ) -> dict[str, Any]:
        """
        Create or update a custom metric.

        Existing IDs are updated.
        Missing IDs are generated.
        """

        normalized = validate_metric_config(
            config
        )

        metrics = self.list_metrics()

        metric_id = normalized.get("metric_id")

        if not metric_id:
            metric_id = "CUSTOM_" + uuid.uuid4().hex[:12]
            normalized["metric_id"] = metric_id

        existing = next(
            (
                metric
                for metric in metrics
                if metric["metric_id"] == metric_id
            ),
            None,
        )

        now = _timestamp()

        normalized["created_at"] = (
            existing["created_at"]
            if existing
            else now
        )

        normalized["updated_at"] = now

        if existing:
            metrics = [
                normalized
                if metric["metric_id"] == metric_id
                else metric
                for metric in metrics
            ]
        else:
            metrics.append(normalized)

        self._write_metrics(metrics)

        return deepcopy(normalized)

    def duplicate_metric(
        self,
        metric_id: str,
    ) -> dict[str, Any]:
        """Create a copy with a new metric ID."""

        existing = self.get_metric(metric_id)

        if existing is None:
            raise MetricStoreError(
                f"Metric not found: {metric_id}"
            )

        duplicate = deepcopy(existing)

        duplicate["metric_id"] = ""
        duplicate["name"] = (
            duplicate["name"] + " (Copy)"
        )

        duplicate.pop("created_at", None)
        duplicate.pop("updated_at", None)

        return self.save_metric(duplicate)

    def set_enabled(
        self,
        metric_id: str,
        enabled: bool,
    ) -> dict[str, Any]:
        """Enable or disable a saved metric."""

        if not isinstance(enabled, bool):
            raise MetricStoreError(
                "Enabled must be True or False."
            )

        existing = self.get_metric(metric_id)

        if existing is None:
            raise MetricStoreError(
                f"Metric not found: {metric_id}"
            )

        existing["enabled"] = enabled

        return self.save_metric(existing)

    def delete_metric(
        self,
        metric_id: str,
    ) -> bool:
        """Delete a saved metric by ID."""

        metrics = self.list_metrics()

        remaining = [
            metric
            for metric in metrics
            if metric["metric_id"] != metric_id
        ]

        if len(remaining) == len(metrics):
            return False

        self._write_metrics(remaining)

        return True