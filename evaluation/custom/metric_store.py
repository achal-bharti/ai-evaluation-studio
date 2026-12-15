from __future__ import annotations

import json
import os
import tempfile
import uuid

from copy import deepcopy
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from evaluation.custom.metric_schema import (
    validate_custom_metric_schema,
)


class CustomMetricStoreError(RuntimeError):
    """Raised when custom metric storage fails."""


PROJECT_ROOT = Path(__file__).resolve().parents[2]

DEFAULT_STORE_PATH = (
    PROJECT_ROOT / "data" / "custom_metrics.json"
)

LEGACY_STORE_PATH = (
    PROJECT_ROOT / "data" / "custom_multiturn_metrics.json"
)


def _now() -> str:
    return datetime.now(timezone.utc).isoformat()


class CustomMetricStore:
    """
    Shared storage for single-turn and multi-turn
    custom evaluation metrics.
    """

    def __init__(
        self,
        file_path: str | Path | None = None,
    ):
        self.file_path = Path(
            file_path
            if file_path is not None
            else DEFAULT_STORE_PATH
        )

        self.file_path.parent.mkdir(
            parents=True,
            exist_ok=True,
        )

    def _read(self) -> list[dict[str, Any]]:
        """Read and validate saved metrics."""

        if not self.file_path.exists():
            return []

        try:
            with self.file_path.open(
                "r",
                encoding="utf-8-sig",
            ) as file:
                data = json.load(file)

        except (OSError, json.JSONDecodeError) as error:
            raise CustomMetricStoreError(
                f"Unable to read metrics: {error}"
            ) from error

        if not isinstance(data, list):
            raise CustomMetricStoreError(
                "Metric storage must contain a JSON list."
            )

        metrics = []
        seen_ids = set()

        for item in data:

            if not isinstance(item, dict):
                raise CustomMetricStoreError(
                    "Stored metric must be an object."
                )

            try:
                metric = validate_custom_metric_schema(item)
            except ValueError as error:
                raise CustomMetricStoreError(
                    f"Invalid stored metric: {error}"
                ) from error

            metric_id = metric["metric_id"]

            if not metric_id:
                raise CustomMetricStoreError(
                    "Stored metric ID is missing."
                )

            if metric_id in seen_ids:
                raise CustomMetricStoreError(
                    f"Duplicate metric ID: {metric_id}"
                )

            seen_ids.add(metric_id)

            metric["created_at"] = item.get("created_at")
            metric["updated_at"] = item.get("updated_at")

            metrics.append(metric)

        return metrics

    def _write(
        self,
        metrics: list[dict[str, Any]],
    ) -> None:
        """Write metric configurations atomically."""

        temporary_path = None

        try:
            with tempfile.NamedTemporaryFile(
                mode="w",
                encoding="utf-8",
                suffix=".tmp",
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

        except OSError as error:
            raise CustomMetricStoreError(
                f"Unable to save metrics: {error}"
            ) from error

        finally:
            if (
                temporary_path is not None
                and temporary_path.exists()
            ):
                temporary_path.unlink()

    def list_metrics(
        self,
        evaluation_mode: str | None = None,
    ) -> list[dict[str, Any]]:
        """List metrics, optionally filtered by mode."""

        if evaluation_mode not in {
            None,
            "single_turn",
            "multi_turn",
        }:
            raise CustomMetricStoreError(
                "Invalid evaluation mode."
            )

        metrics = self._read()

        if evaluation_mode is not None:
            metrics = [
                metric
                for metric in metrics
                if metric["evaluation_mode"] == evaluation_mode
            ]

        return deepcopy(metrics)

    def get_metric(
        self,
        metric_id: str,
    ) -> dict[str, Any] | None:
        """Retrieve a metric by ID."""

        for metric in self._read():
            if metric["metric_id"] == metric_id:
                return deepcopy(metric)

        return None

    def save_metric(
        self,
        config: dict[str, Any],
    ) -> dict[str, Any]:
        """Create or update a custom metric."""

        normalized = validate_custom_metric_schema(config)

        metrics = self._read()

        metric_id = normalized["metric_id"]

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

        if existing is not None:
            if (
                existing["evaluation_mode"]
                != normalized["evaluation_mode"]
            ):
                raise CustomMetricStoreError(
                    "Cannot change the evaluation mode "
                    "of an existing metric."
                )

        now = _now()

        normalized["created_at"] = (
            existing["created_at"]
            if existing is not None
            else now
        )

        normalized["updated_at"] = now

        if existing is None:
            metrics.append(normalized)
        else:
            metrics = [
                normalized
                if metric["metric_id"] == metric_id
                else metric
                for metric in metrics
            ]

        self._write(metrics)

        return deepcopy(normalized)

    def duplicate_metric(
        self,
        metric_id: str,
    ) -> dict[str, Any]:
        """Duplicate a metric using a new ID."""

        existing = self.get_metric(metric_id)

        if existing is None:
            raise CustomMetricStoreError(
                f"Metric not found: {metric_id}"
            )

        duplicate = deepcopy(existing)

        duplicate["metric_id"] = ""
        duplicate["name"] += " (Copy)"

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
            raise CustomMetricStoreError(
                "Enabled must be boolean."
            )

        metric = self.get_metric(metric_id)

        if metric is None:
            raise CustomMetricStoreError(
                f"Metric not found: {metric_id}"
            )

        metric["enabled"] = enabled

        return self.save_metric(metric)

    def delete_metric(
        self,
        metric_id: str,
    ) -> bool:
        """Delete a metric by ID."""

        metrics = self._read()

        remaining = [
            metric
            for metric in metrics
            if metric["metric_id"] != metric_id
        ]

        if len(remaining) == len(metrics):
            return False

        self._write(remaining)

        return True

    def import_legacy_metrics(
        self,
        legacy_path: str | Path | None = None,
    ) -> dict[str, Any]:
        """
        Import previously saved multi-turn metrics.

        Existing metrics are never overwritten.
        The legacy source file is never modified.

        Import is idempotent: importing the same
        legacy file twice does not duplicate metrics.
        """

        source = Path(
            legacy_path
            if legacy_path is not None
            else LEGACY_STORE_PATH
        )

        if not source.exists():
            return {
                "imported": 0,
                "skipped": 0,
                "status": "NO_LEGACY_FILE",
            }

        if source.resolve() == self.file_path.resolve():
            raise CustomMetricStoreError(
                "Legacy source and destination must differ."
            )

        try:
            with source.open(
                "r",
                encoding="utf-8-sig",
            ) as file:
                legacy_data = json.load(file)

        except (OSError, json.JSONDecodeError) as error:
            raise CustomMetricStoreError(
                f"Unable to read legacy metrics: {error}"
            ) from error

        if not isinstance(legacy_data, list):
            raise CustomMetricStoreError(
                "Legacy metrics must contain a JSON list."
            )

        existing = self._read()

        existing_ids = {
            metric["metric_id"]
            for metric in existing
        }

        imported = 0
        skipped = 0
        pending = []
        now = _now()

        for item in legacy_data:

            if not isinstance(item, dict):
                raise CustomMetricStoreError(
                    "Legacy metric must be an object."
                )

            candidate = deepcopy(item)

            candidate["evaluation_mode"] = "multi_turn"

            candidate.setdefault(
                "evaluation_level",
                "conversation",
            )

            candidate.setdefault(
                "evaluation_method",
                "llm_judge",
            )

            try:
                normalized = validate_custom_metric_schema(
                    candidate
                )
            except ValueError as error:
                raise CustomMetricStoreError(
                    f"Invalid legacy metric: {error}"
                ) from error

            metric_id = normalized["metric_id"]

            if not metric_id:
                raise CustomMetricStoreError(
                    "Legacy metric ID is missing."
                )

            if metric_id in existing_ids:
                skipped += 1
                continue

            existing_ids.add(metric_id)

            normalized["created_at"] = (
                item.get("created_at") or now
            )

            normalized["updated_at"] = (
                item.get("updated_at") or now
            )

            pending.append(normalized)
            imported += 1

        if pending:
            self._write(existing + pending)

        return {
            "imported": imported,
            "skipped": skipped,
            "status": "COMPLETED",
        }