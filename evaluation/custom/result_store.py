from __future__ import annotations

import os
import tempfile

from pathlib import Path
from typing import Any

import pandas as pd

from core.run_store import RunStore


class CustomResultStoreError(RuntimeError):
    """Raised when custom result storage fails."""


CUSTOM_RESULT_COLUMNS = [
    "test_id",
    "metric",
    "engine",
    "status",
    "score",
    "threshold",
    "passed",
    "reason",
    "judge_provider",
    "aggregation",
    "successful_runs",
    "requested_runs",
    "error_count",
    "unstable",
]


class CustomMetricResultStore:
    """
    Store custom metric results under an existing run ID.

    Does not modify DeepEval raw_results.csv
    or results.csv.
    """

    def __init__(
        self,
        run_id: str,
    ):
        if not isinstance(run_id, str) or not run_id.strip():
            raise CustomResultStoreError(
                "A valid run ID is required."
            )

        self.run_store = RunStore(run_id=run_id)

        self.run_id = self.run_store.run_id

        self.file_path = (
            self.run_store.run_dir
            / "custom_metric_results.csv"
        )

    def load_results(self) -> pd.DataFrame:
        """Load previously saved custom metric results."""

        if not self.file_path.exists():
            return pd.DataFrame(
                columns=CUSTOM_RESULT_COLUMNS
            )

        try:
            return pd.read_csv(
                self.file_path,
                encoding="utf-8-sig",
            )

        except pd.errors.EmptyDataError:
            return pd.DataFrame(
                columns=CUSTOM_RESULT_COLUMNS
            )

        except Exception as error:
            raise CustomResultStoreError(
                f"Unable to load custom results: {error}"
            ) from error

    def save_results(
        self,
        results: pd.DataFrame,
    ) -> None:
        """
        Save custom results using atomic replacement.

        Existing DeepEval files remain untouched.
        """

        if not isinstance(results, pd.DataFrame):
            raise CustomResultStoreError(
                "Results must be a Pandas DataFrame."
            )

        missing = [
            column
            for column in CUSTOM_RESULT_COLUMNS
            if column not in results.columns
        ]

        if missing:
            raise CustomResultStoreError(
                "Missing result columns: "
                + ", ".join(missing)
            )

        selected = results[
            CUSTOM_RESULT_COLUMNS
        ].copy()

        temporary_path = None

        try:
            with tempfile.NamedTemporaryFile(
                mode="w",
                encoding="utf-8-sig",
                suffix=".csv",
                dir=self.file_path.parent,
                delete=False,
                newline="",
            ) as temporary_file:

                temporary_path = Path(
                    temporary_file.name
                )

                selected.to_csv(
                    temporary_file,
                    index=False,
                )

                temporary_file.flush()
                os.fsync(
                    temporary_file.fileno()
                )

            os.replace(
                temporary_path,
                self.file_path,
            )

        except Exception as error:
            raise CustomResultStoreError(
                f"Unable to save custom results: {error}"
            ) from error

        finally:
            if (
                temporary_path is not None
                and temporary_path.exists()
            ):
                temporary_path.unlink()

    def append_results(
        self,
        results: pd.DataFrame,
    ) -> None:
        """
        Append custom results to existing records.

        This does not deduplicate repeated evaluations.
        """

        existing = self.load_results()

        combined = pd.concat(
            [existing, results],
            ignore_index=True,
        )

        self.save_results(combined)