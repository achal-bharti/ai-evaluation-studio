from __future__ import annotations

from pathlib import Path
from typing import Any

import pandas as pd

from security.promptfoo_config import (
    generate_promptfoo_config,
)

from security.promptfoo_runner import (
    run_promptfoo,
)

from security.multi_turn.promptfoo_adapter import (
    prepare_multiturn_promptfoo_dataframe,
    recover_multiturn_identity,
)

PROJECT_ROOT = Path(__file__).resolve().parents[2]

DEFAULT_MULTITURN_CONFIG = (
    PROJECT_ROOT
    / "promptfoo"
    / "generated_multiturn_config.yaml"
)

class MultiTurnPromptfooError(RuntimeError):
    """Raised when multi-turn Promptfoo execution fails."""


def _normalize_multiturn_results(
    results: pd.DataFrame,
) -> pd.DataFrame:
    """
    Add conversation and turn identifiers
    to normalized Promptfoo findings.
    """

    if not isinstance(results, pd.DataFrame):
        raise MultiTurnPromptfooError(
            "Promptfoo results must be a DataFrame."
        )

    normalized = results.copy()

    if normalized.empty:
        normalized["scenario_id"] = pd.Series(dtype="str")
        normalized["turn_id"] = pd.Series(dtype="Int64")
        normalized["evaluation_mode"] = pd.Series(dtype="str")
        return normalized

    if "test_id" not in normalized.columns:
        raise MultiTurnPromptfooError(
            "Promptfoo results are missing test_id."
        )

    scenario_ids = []
    turn_ids = []

    for test_id in normalized["test_id"]:

        identity = recover_multiturn_identity(
            str(test_id)
        )

        scenario_ids.append(
            identity["scenario_id"]
        )

        turn_ids.append(
            identity["turn_id"]
        )

    normalized["scenario_id"] = scenario_ids
    normalized["turn_id"] = turn_ids
    normalized["evaluation_mode"] = "multi_turn"

    return normalized


def run_multiturn_promptfoo(
    scenarios: list[dict[str, Any]],
    categories: list[str],
    config_path: str | Path | None = None,
    timeout_seconds: int = 300,
    dry_run: bool = True,
) -> dict[str, Any]:
    """
    Execute Promptfoo assertions against recorded
    multi-turn chatbot responses.

    dry_run=True:
        Prepare the configuration without executing
        Promptfoo.

    dry_run=False:
        Execute the existing Promptfoo runner.

    No live chatbot calls are performed.
    """

    if not isinstance(scenarios, list) or not scenarios:
        raise MultiTurnPromptfooError(
            "At least one scenario is required."
        )

    if not isinstance(categories, list) or not categories:
        raise MultiTurnPromptfooError(
            "Select at least one Promptfoo category."
        )

    if any(
        not isinstance(category, str)
        or not category.strip()
        for category in categories
    ):
        raise MultiTurnPromptfooError(
            "Categories must contain nonempty strings."
        )

    if (
        type(timeout_seconds) is not int
        or timeout_seconds <= 0
    ):
        raise MultiTurnPromptfooError(
            "Timeout must be a positive integer."
        )

    # ---------------------------------------
    # PREPARE RECORDED CONVERSATION TURNS
    # ---------------------------------------

    dataframe = prepare_multiturn_promptfoo_dataframe(
        scenarios
    )

    if dataframe.empty:
        raise MultiTurnPromptfooError(
            "No valid conversation turns were found."
        )

    # ---------------------------------------
    # GENERATE EXISTING PROMPTFOO CONFIG
    # ---------------------------------------

    try:
        generated_config = generate_promptfoo_config(
            dataframe=dataframe,
            categories=categories,
            output_path=(
                Path(config_path)
                if config_path is not None
                else DEFAULT_MULTITURN_CONFIG
            ),
        )


    except Exception as error:
        raise MultiTurnPromptfooError(
            f"Unable to generate Promptfoo config: {error}"
        ) from error

    # ---------------------------------------
    # DRY RUN
    # ---------------------------------------

    if dry_run:
        return {
            "status": "PREPARED",
            "engine": "promptfoo",
            "evaluation_mode": "multi_turn",
            "total_conversations": len(scenarios),
            "total_turns": len(dataframe),
            "categories": categories,
            "config_path": str(generated_config),
            "results": pd.DataFrame(),
            "errors": [],
        }

    # ---------------------------------------
    # EXECUTE EXISTING PROMPTFOO RUNNER
    # ---------------------------------------

    try:
        execution = run_promptfoo(
            config_path=generated_config,
            timeout_seconds=timeout_seconds,
        )

        normalized = _normalize_multiturn_results(
            execution["results"]
        )
        # ---------------------------------------
        # DETECT PROMPTFOO PROVIDER ERRORS
        # ---------------------------------------

        if not normalized.empty:

            if "reason" in normalized.columns:

                error_pattern = (
                    "Python worker exited|"
                    "PythonShell|"
                    "provider error|"
                    "provider failed|"
                    "Failed to load provider"
                )

                provider_errors = normalized[
                    "reason"
                ].fillna("").astype(str).str.contains(
                    error_pattern,
                    case=False,
                    regex=True,
                )

                if provider_errors.any():

                    normalized.loc[
                        provider_errors,
                        "status",
                    ] = "NOT_EVALUATED"

                    normalized.loc[
                        provider_errors,
                        "evaluation_error",
                    ] = True

                    normalized.loc[
                        ~provider_errors,
                        "evaluation_error",
                    ] = False

        return {
            "status": "COMPLETED",
            "engine": "promptfoo",
            "evaluation_mode": "multi_turn",
            "total_conversations": len(scenarios),
            "total_turns": len(dataframe),
            "categories": categories,
            "config_path": str(generated_config),
            "eval_id": execution.get("eval_id", ""),
            "output_file": execution.get("output_file", ""),
            "returncode": execution.get("returncode"),
            "results": normalized,
            "errors": [],
        }

    except Exception as error:
        raise MultiTurnPromptfooError(
            f"Multi-turn Promptfoo execution failed: {error}"
        ) from error