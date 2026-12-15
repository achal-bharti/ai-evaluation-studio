from __future__ import annotations

from typing import Any

import pandas as pd

from core.run_store import RunStore

from evaluation.custom.result_store import (
    CustomMetricResultStore,
)

from evaluation.custom.result_adapter import (
    combine_single_turn_results,
)


class UnifiedHistoryError(RuntimeError):
    """Raised when unified run history cannot be loaded."""


def load_unified_single_turn_history(
    run_id: str,
) -> dict[str, Any]:
    """
    Load predefined DeepEval and custom metric
    results belonging to the same run ID.

    This function is read-only.

    It does not modify existing run files.
    """

    if not isinstance(run_id, str) or not run_id.strip():
        raise UnifiedHistoryError(
            "A valid run ID is required."
        )

    run_store = RunStore(run_id=run_id)

    # ---------------------------------------
    # LOAD DEEPEVAL RESULTS
    # ---------------------------------------

    deepeval_results = (
        run_store.load_aggregated_results()
    )

    # ---------------------------------------
    # LOAD CUSTOM RESULTS
    # ---------------------------------------

    custom_store = CustomMetricResultStore(
        run_id=run_id
    )

    custom_results = custom_store.load_results()

    # ---------------------------------------
    # NORMALIZE RESULTS
    # ---------------------------------------

    if deepeval_results.empty:
        deepeval_results = None

    if custom_results.empty:
        custom_records = []
    else:
        custom_records = custom_results.to_dict(
            orient="records"
        )

    unified = combine_single_turn_results(
        deepeval_results=deepeval_results,
        custom_results=custom_records,
    )

    # ---------------------------------------
    # SUMMARY
    # ---------------------------------------

    passed = int(
        (unified["status"] == "PASS").sum()
    )

    failed = int(
        (unified["status"] == "FAIL").sum()
    )

    incomplete = int(
        unified["status"].isin([
            "NOT_EVALUATED",
            "PARTIALLY_EVALUATED",
        ]).sum()
    )

    return {
        "run_id": run_id,
        "status": "LOADED",
        "total_results": len(unified),
        "passed": passed,
        "failed": failed,
        "incomplete": incomplete,
        "deepeval_results": (
            0
            if deepeval_results is None
            else len(deepeval_results)
        ),
        "custom_results": len(custom_records),
        "unified_results": unified,
    }