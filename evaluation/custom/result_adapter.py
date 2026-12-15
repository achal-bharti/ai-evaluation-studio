from __future__ import annotations

import math
from typing import Any

import pandas as pd


class CustomResultAdapterError(ValueError):
    """Raised when evaluation results cannot be normalized."""


UNIFIED_COLUMNS = [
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


def _clean_value(value: Any) -> Any:
    """Convert missing Pandas values into None."""

    if value is None:
        return None

    if isinstance(value, (dict, list, tuple)):
        return value

    try:
        missing = pd.isna(value)

        if isinstance(missing, bool) and missing:
            return None

    except (TypeError, ValueError):
        pass

    return value


def _clean_score(value: Any) -> float | None:
    """Validate and normalize an evaluation score."""

    value = _clean_value(value)

    if value is None:
        return None

    if isinstance(value, bool):
        raise CustomResultAdapterError(
            "Score cannot be a boolean."
        )

    try:
        score = float(value)
    except (TypeError, ValueError) as error:
        raise CustomResultAdapterError(
            f"Invalid score: {value}"
        ) from error

    if not math.isfinite(score) or not 0 <= score <= 1:
        raise CustomResultAdapterError(
            "Score must be between 0 and 1."
        )

    return round(score, 4)


def _normalize_status(
    status: str,
    passed: bool | None,
) -> str:
    """Normalize evaluation status consistently."""

    status = str(status or "").upper()

    if status in {"PASS", "FAIL"}:
        return status

    if status == "EVALUATED":
        if passed is True:
            return "PASS"

        if passed is False:
            return "FAIL"

    if status in {
        "NOT_EVALUATED",
        "NOT_APPLICABLE",
        "PARTIALLY_EVALUATED",
    }:
        return status

    return "NOT_EVALUATED"


def normalize_deepeval_results(
    aggregated_results: pd.DataFrame,
) -> list[dict[str, Any]]:
    """
    Convert existing DeepEval aggregated results
    into unified evaluation records.
    """

    if not isinstance(aggregated_results, pd.DataFrame):
        raise CustomResultAdapterError(
            "DeepEval results must be a DataFrame."
        )

    if aggregated_results.empty:
        return []

    required_columns = {
        "test_id",
        "metric",
        "status",
        "final_score",
        "threshold",
        "passed",
    }

    missing = required_columns - set(
        aggregated_results.columns
    )

    if missing:
        raise CustomResultAdapterError(
            "Missing DeepEval columns: "
            + ", ".join(sorted(missing))
        )

    normalized = []

    for _, row in aggregated_results.iterrows():

        score = _clean_score(
            row.get("final_score")
        )

        threshold = _clean_score(
            row.get("threshold")
        )

        passed = _clean_value(
            row.get("passed")
        )

        if passed is not None:
            passed = bool(passed)

        status = _normalize_status(
            row.get("status"),
            passed,
        )

        if status in {
            "NOT_EVALUATED",
            "NOT_APPLICABLE",
        }:
            score = None
            passed = None

        reason = _clean_value(
            row.get("reasons")
        )

        if not reason:
            reason = _clean_value(
                row.get("errors")
            )

        normalized.append({
            "test_id": str(row["test_id"]),
            "metric": str(row["metric"]),
            "engine": "deepeval",
            "status": status,
            "score": score,
            "threshold": threshold,
            "passed": passed,
            "reason": str(reason or ""),
            "judge_provider": str(
                _clean_value(
                    row.get("judge_provider")
                ) or ""
            ),
            "aggregation": _clean_value(
                row.get("aggregation")
            ),
            "successful_runs": _clean_value(
                row.get("successful_runs")
            ),
            "requested_runs": _clean_value(
                row.get("requested_runs")
            ),
            "error_count": _clean_value(
                row.get("error_count")
            ),
            "unstable": _clean_value(
                row.get("unstable")
            ),
        })

    return normalized


def normalize_custom_results(
    custom_results: list[dict[str, Any]],
    judge_provider: str = "GitHub Copilot CLI",
) -> list[dict[str, Any]]:
    """
    Convert custom single-turn metric results
    into unified evaluation records.
    """

    if not isinstance(custom_results, list):
        raise CustomResultAdapterError(
            "Custom results must be a list."
        )

    normalized = []

    for result in custom_results:

        if not isinstance(result, dict):
            raise CustomResultAdapterError(
                "Each custom result must be a dictionary."
            )

        score = _clean_score(
            result.get("score")
        )

        threshold = _clean_score(
            result.get("threshold")
        )

        passed = result.get("passed")

        if passed is not None and not isinstance(
            passed, bool
        ):
            raise CustomResultAdapterError(
                "Custom result passed must be boolean or None."
            )

        status = _normalize_status(
            result.get("status", ""),
            passed,
        )

        if status in {
            "NOT_EVALUATED",
            "NOT_APPLICABLE",
        }:
            score = None
            passed = None

        normalized.append({
            "test_id": str(
                result.get("test_id") or ""
            ),
            "metric": str(
                result.get("metric") or ""
            ),
            "engine": "custom_llm_judge",
            "status": status,
            "score": score,
            "threshold": threshold,
            "passed": passed,
            "reason": str(
                result.get("reason") or ""
            ),
            "judge_provider": judge_provider,
            "aggregation": None,
            "successful_runs": (
                1 if status in {"PASS", "FAIL"} else 0
            ),
            "requested_runs": 1,
            "error_count": (
                1 if status == "NOT_EVALUATED" else 0
            ),
            "unstable": None,
        })

    return normalized


def combine_single_turn_results(
    deepeval_results: pd.DataFrame | None = None,
    custom_results: list[dict[str, Any]] | None = None,
    judge_provider: str = "GitHub Copilot CLI",
) -> pd.DataFrame:
    """
    Combine predefined DeepEval and custom
    single-turn metric results.

    Returns one standardized Pandas DataFrame.

    Does not execute evaluations or modify run history.
    """

    combined = []

    if deepeval_results is not None:
        combined.extend(
            normalize_deepeval_results(
                deepeval_results
            )
        )

    if custom_results is not None:
        combined.extend(
            normalize_custom_results(
                custom_results,
                judge_provider=judge_provider,
            )
        )

    if not combined:
        return pd.DataFrame(
            columns=UNIFIED_COLUMNS
        )

    dataframe = pd.DataFrame(
        combined,
        columns=UNIFIED_COLUMNS,
    )

    return dataframe