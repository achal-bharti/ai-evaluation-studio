from __future__ import annotations

import json
import os
import tempfile
from pathlib import Path
from typing import Any

from core.run_store import RunStore


class MultiTurnResultStoreError(RuntimeError):
    """Raised when multi-turn result storage fails."""


RESULT_FILES = {
    "quality": "multiturn_quality.json",
    "guardrails": "multiturn_guardrails.json",
    "redteam": "multiturn_redteam.json",
}


class MultiTurnResultStore:
    """Store multi-turn results without changing DeepEval files."""

    def __init__(self, run_id: str):
        if not isinstance(run_id, str) or not run_id.strip():
            raise MultiTurnResultStoreError(
                "A valid run ID is required."
            )

        self.run_store = RunStore(run_id=run_id)
        self.run_id = self.run_store.run_id
        self.run_dir = self.run_store.run_dir

    def _path(self, result_type: str) -> Path:
        if result_type not in RESULT_FILES:
            raise MultiTurnResultStoreError(
                f"Unsupported result type: {result_type}"
            )

        return self.run_dir / RESULT_FILES[result_type]

    def save_results(
        self,
        result_type: str,
        results: list[dict[str, Any]],
    ) -> None:
        """Atomically save results for one evaluation type."""

        if not isinstance(results, list):
            raise MultiTurnResultStoreError(
                "Results must be a list."
            )

        if not all(isinstance(item, dict) for item in results):
            raise MultiTurnResultStoreError(
                "Each result must be a dictionary."
            )

        path = self._path(result_type)
        temporary_path = None

        try:
            with tempfile.NamedTemporaryFile(
                mode="w",
                encoding="utf-8",
                suffix=".tmp",
                dir=self.run_dir,
                delete=False,
            ) as file:
                temporary_path = Path(file.name)

                json.dump(
                    results,
                    file,
                    indent=2,
                    ensure_ascii=False,
                    default=str,
                )

                file.flush()
                os.fsync(file.fileno())

            os.replace(temporary_path, path)

        except Exception as error:
            raise MultiTurnResultStoreError(
                f"Unable to save {result_type} results: {error}"
            ) from error

        finally:
            if temporary_path and temporary_path.exists():
                temporary_path.unlink()

    def load_results(
        self,
        result_type: str,
    ) -> list[dict[str, Any]]:
        """Load saved results for one evaluation type."""

        path = self._path(result_type)

        if not path.exists():
            return []

        try:
            with path.open("r", encoding="utf-8-sig") as file:
                data = json.load(file)

        except (OSError, json.JSONDecodeError) as error:
            raise MultiTurnResultStoreError(
                f"Unable to load {result_type} results: {error}"
            ) from error

        if not isinstance(data, list):
            raise MultiTurnResultStoreError(
                "Stored results must be a list."
            )

        return data

    def save_unified_run(
        self,
        evaluation_result: dict[str, Any],
    ) -> None:
        """Save all three multi-turn result collections."""

        if not isinstance(evaluation_result, dict):
            raise MultiTurnResultStoreError(
                "Evaluation result must be a dictionary."
            )

        for result_type, key in [
            ("quality", "quality_results"),
            ("guardrails", "guardrail_results"),
            ("redteam", "redteam_results"),
        ]:
            self.save_results(
                result_type,
                evaluation_result.get(key, []),
            )

    def load_unified_run(self) -> dict[str, Any]:
        """Load all saved multi-turn result collections."""

        return {
            "run_id": self.run_id,
            "quality_results": self.load_results("quality"),
            "guardrail_results": self.load_results("guardrails"),
            "redteam_results": self.load_results("redteam"),
        }