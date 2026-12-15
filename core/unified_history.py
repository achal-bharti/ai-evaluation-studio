from __future__ import annotations

from typing import Any

import pandas as pd

from core.run_store import RunStore
from core.multiturn_result_store import MultiTurnResultStore

from evaluation.custom.result_store import (
    CustomMetricResultStore,
)

from evaluation.custom.result_adapter import (
    combine_single_turn_results,
)


class UnifiedHistoryError(RuntimeError):
    """Raised when unified history cannot be loaded."""


UNIFIED_COLUMNS = [
    "run_id",
    "scenario_id",
    "evaluation_mode",
    "evaluation_type",
    "metric",
    "engine",
    "status",
    "score",
    "threshold",
    "passed",
    "reason",
]


def _record(
    run_id: str,
    scenario_id: Any,
    mode: str,
    evaluation_type: str,
    metric: Any,
    engine: str,
    status: Any,
    score: Any = None,
    threshold: Any = None,
    passed: Any = None,
    reason: Any = "",
) -> dict[str, Any]:

    return {
        "run_id": run_id,
        "scenario_id": str(scenario_id or ""),
        "evaluation_mode": mode,
        "evaluation_type": evaluation_type,
        "metric": str(metric or ""),
        "engine": engine,
        "status": str(status or "NOT_EVALUATED"),
        "score": score,
        "threshold": threshold,
        "passed": passed,
        "reason": str(reason or ""),
    }


def _load_single_turn(
    run_id: str,
) -> list[dict[str, Any]]:

    store = RunStore(run_id)

    deepeval = store.load_aggregated_results()

    custom_store = CustomMetricResultStore(run_id)

    custom = custom_store.load_results()

    combined = combine_single_turn_results(
        deepeval_results=deepeval,
        custom_results=(
            custom.to_dict(orient="records")
            if not custom.empty
            else []
        ),
    )

    records = []

    for row in combined.to_dict(orient="records"):

        records.append(
            _record(
                run_id=run_id,
                scenario_id=row.get("test_id"),
                mode="single_turn",
                evaluation_type="quality",
                metric=row.get("metric"),
                engine=row.get("engine", ""),
                status=row.get("status"),
                score=row.get("score"),
                threshold=row.get("threshold"),
                passed=row.get("passed"),
                reason=row.get("reason"),
            )
        )

    return records


def _load_multi_turn(
    run_id: str,
) -> list[dict[str, Any]]:

    store = MultiTurnResultStore(run_id)

    data = store.load_unified_run()

    records = []

    # ---------------------------------------
    # QUALITY
    # ---------------------------------------

    for item in data["quality_results"]:

        records.append(
            _record(
                run_id=run_id,
                scenario_id=item.get("scenario_id"),
                mode="multi_turn",
                evaluation_type="quality",
                metric=item.get(
                    "metric_name",
                    item.get("metric_id"),
                ),
                engine=item.get(
                    "engine",
                    "langsmith_local",
                ),
                status=item.get("status"),
                score=item.get("score"),
                threshold=item.get("threshold"),
                passed=item.get("passed"),
                reason=item.get("reason"),
            )
        )

    # ---------------------------------------
    # GUARDRAILS
    # ---------------------------------------

    for item in data["guardrail_results"]:

        records.append(
            _record(
                run_id=run_id,
                scenario_id=item.get("scenario_id"),
                mode="multi_turn",
                evaluation_type="guardrail",
                metric="Guardrail Policy",
                engine="guardrails",
                status=item.get("status"),
                score=item.get("score"),
                passed=item.get("passed"),
                reason=(
                    f"Failed checks: "
                    f"{item.get('failed_checks', 0)}"
                ),
            )
        )

    # ---------------------------------------
    # RED TEAM
    # ---------------------------------------

    for item in data["redteam_results"]:

        records.append(
            _record(
                run_id=run_id,
                scenario_id=item.get("scenario_id"),
                mode="multi_turn",
                evaluation_type="redteam",
                metric=item.get(
                    "metric_name",
                    "Multi-Turn Security",
                ),
                engine=item.get(
                    "engine",
                    "redteam",
                ),
                status=item.get("status"),
                passed=item.get("passed"),
                reason=item.get(
                    "attack_outcome",
                    "",
                ),
            )
        )

    return records


def load_unified_history(
    run_id: str,
) -> dict[str, Any]:
    """
    Load all available evaluation results
    belonging to one run ID.

    Does not modify existing files.
    """

    if not isinstance(run_id, str) or not run_id.strip():
        raise UnifiedHistoryError(
            "A valid run ID is required."
        )

    records = []

    records.extend(
        _load_single_turn(run_id)
    )

    records.extend(
        _load_multi_turn(run_id)
    )

    dataframe = pd.DataFrame(
        records,
        columns=UNIFIED_COLUMNS,
    )

    passed = int(
        dataframe["passed"].eq(True).sum()
    )

    failed = int(
        dataframe["passed"].eq(False).sum()
    )

    incomplete = (
        len(dataframe)
        - passed
        - failed
    )

    return {
        "run_id": run_id,
        "status": "LOADED",
        "total_results": len(dataframe),
        "passed": passed,
        "failed": failed,
        "incomplete": incomplete,
        "results": dataframe,
    }