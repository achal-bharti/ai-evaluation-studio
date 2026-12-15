from __future__ import annotations

from typing import Any, Callable

from core.evaluation_router import route_dataset

from evaluation.multi_turn.plan_aware_runner import (
    run_plan_aware_evaluation,
)

from guardrails.multi_turn.runner import (
    evaluate_multiturn_guardrails,
    evaluate_saved_multiturn_policy,
)

from guardrails.multi_turn.conversation_rules import (
    evaluate_conversation_rules,
)

from guardrails.multi_turn.result_adapter import (
    combine_multiturn_guardrail_results,
)

from guardrails.profiles import ProfileStore

from security.multi_turn.runner import (
    evaluate_recorded_attack,
)

from security.multi_turn.result_adapter import (
    normalize_redteam_result,
    combine_multiturn_redteam_results,
)

from security.multi_turn.promptfoo_execution import (
    run_multiturn_promptfoo,
)

from core.run_store import create_run_id

from core.multiturn_result_store import (
    MultiTurnResultStore,
)


class UnifiedOrchestratorError(RuntimeError):
    """Raised when unified multi-turn execution fails."""


def _split_jobs(
    normalized_dataset: dict[str, Any],
) -> dict[str, list[dict[str, Any]]]:

    if not isinstance(normalized_dataset, dict):
        raise UnifiedOrchestratorError(
            "Dataset must be a dictionary."
        )

    routing = route_dataset(normalized_dataset)

    groups = {
        "quality": [],
        "guardrails": [],
        "redteam": [],
    }

    for job in routing["jobs"]:

        if job.get("mode") != "multi_turn":
            continue

        engine = job.get("engine")

        if engine == "langsmith":
            groups["quality"].append(job)

        elif engine == "guardrails":
            groups["guardrails"].append(job)

        elif engine == "promptfoo":
            groups["redteam"].append(job)

        else:
            raise UnifiedOrchestratorError(
                f"Unsupported multi-turn engine: {engine}"
            )

    return groups


def _evaluate_guardrail_job(
    job: dict[str, Any],
    guardrail_rules: list | None,
    conversation_rules: list | None,
    guardrail_profile_id: str | None,
    guardrail_profile_version: int | None,
    profile_store: ProfileStore | None,
) -> dict[str, Any]:

    scenario = job["scenario"]

    if guardrail_profile_id:

        turn_result = evaluate_saved_multiturn_policy(
            conversation=scenario,
            profile_id=guardrail_profile_id,
            version=guardrail_profile_version,
            store=profile_store,
        )

    else:

        turn_result = evaluate_multiturn_guardrails(
            conversation=scenario,
            rules=guardrail_rules or [],
        )

    conversation_result = evaluate_conversation_rules(
        conversation=scenario,
        rules=conversation_rules or [],
    )

    combined = combine_multiturn_guardrail_results(
        turn_result=turn_result,
        conversation_result=conversation_result,
    )

    combined["scenario_id"] = job["scenario_id"]

    if "policy" in turn_result:
        combined["policy"] = turn_result["policy"]

    return combined


def run_unified_multiturn(
    normalized_dataset: dict[str, Any],
    guardrail_rules: list | None = None,
    conversation_rules: list | None = None,
    judge_generate: Callable | None = None,
    dry_run: bool = True,
    guardrail_profile_id: str | None = None,
    guardrail_profile_version: int | None = None,
    profile_store: ProfileStore | None = None,
    enable_promptfoo: bool = False,
    promptfoo_categories: list[str] | None = None,
    promptfoo_timeout: int = 300,
    run_id: str | None = None,
    save_results: bool = True,
) -> dict[str, Any]:
    """
    Execute unified multi-turn evaluation.

    Supports:
    - LangSmith Local quality metrics
    - Saved or direct Guardrail rules
    - Recorded Red Team attacks
    - Optional Promptfoo recorded-response checks

    Does not execute live chatbot attacks.
    """

    if not isinstance(normalized_dataset, dict):
        raise UnifiedOrchestratorError(
            "Dataset must be a dictionary."
        )

    if guardrail_rules is not None and not isinstance(
        guardrail_rules, list
    ):
        raise UnifiedOrchestratorError(
            "guardrail_rules must be a list."
        )

    if conversation_rules is not None and not isinstance(
        conversation_rules, list
    ):
        raise UnifiedOrchestratorError(
            "conversation_rules must be a list."
        )

    if guardrail_profile_id and guardrail_rules:
        raise UnifiedOrchestratorError(
            "Use either a saved Guardrail policy "
            "or direct rules, not both."
        )

    if (
        guardrail_profile_version is not None
        and not guardrail_profile_id
    ):
        raise UnifiedOrchestratorError(
            "Policy version requires a policy ID."
        )

    if guardrail_profile_version is not None:
        if (
            type(guardrail_profile_version) is not int
            or guardrail_profile_version < 1
        ):
            raise UnifiedOrchestratorError(
                "Policy version must be a positive integer."
            )

    if not isinstance(enable_promptfoo, bool):
        raise UnifiedOrchestratorError(
            "enable_promptfoo must be boolean."
        )

    if promptfoo_categories is None:
        promptfoo_categories = []

    if not isinstance(promptfoo_categories, list):
        raise UnifiedOrchestratorError(
            "Promptfoo categories must be a list."
        )

    if enable_promptfoo and not promptfoo_categories:
        raise UnifiedOrchestratorError(
            "Select Promptfoo categories before execution."
        )

    if (
        type(promptfoo_timeout) is not int
        or promptfoo_timeout <= 0
    ):
        raise UnifiedOrchestratorError(
            "Promptfoo timeout must be positive."
        )
    # ---------------------------------------
    # RUN TRACKING
    # ---------------------------------------

    if run_id is not None:
        if not isinstance(run_id, str) or not run_id.strip():
            raise UnifiedOrchestratorError(
                "Run ID must be a nonempty string."
            )

    if not isinstance(save_results, bool):
        raise UnifiedOrchestratorError(
            "save_results must be boolean."
        )

    resolved_run_id = run_id

    groups = _split_jobs(normalized_dataset)

    quality_jobs = groups["quality"]
    guardrail_jobs = groups["guardrails"]
    redteam_jobs = groups["redteam"]

    all_jobs = (
        quality_jobs
        + guardrail_jobs
        + redteam_jobs
    )

    execution_plan = []

    for job in all_jobs:

        item = {
            "scenario_id": job["scenario_id"],
            "engine": job["engine"],
            "checks": list(job.get("checks", [])),
        }

        if job["engine"] == "guardrails":
            item["policy_id"] = guardrail_profile_id
            item["policy_version"] = guardrail_profile_version

        if job["engine"] == "promptfoo":
            item["promptfoo_enabled"] = enable_promptfoo
            item["promptfoo_categories"] = list(
                promptfoo_categories
            )

        execution_plan.append(item)

    if dry_run:

        return {
            "status": "PREPARED",
            "total_jobs": len(all_jobs),
            "execution_plan": execution_plan,
            "quality_results": [],
            "guardrail_results": [],
            "redteam_results": [],
            "errors": [],
            "run_id": resolved_run_id,
            "results_saved": False,
        }

    quality_results = []
    guardrail_results = []
    redteam_results = []
    errors = []

    # ---------------------------------------
    # MULTI-TURN QUALITY
    # ---------------------------------------

    if quality_jobs:

        try:

            quality = run_plan_aware_evaluation(
                routed_jobs=quality_jobs,
                judge_generate=judge_generate,
                dry_run=False,
            )

            quality_results.extend(
                quality.get("normalized_results", [])
            )

            errors.extend(
                quality.get("errors", [])
            )

        except Exception as error:

            errors.append({
                "engine": "langsmith_local",
                "error": str(error),
            })

    # ---------------------------------------
    # MULTI-TURN GUARDRAILS
    # ---------------------------------------

    for job in guardrail_jobs:

        try:

            if not (
                guardrail_profile_id
                or guardrail_rules
                or conversation_rules
            ):
                raise UnifiedOrchestratorError(
                    "No Guardrail rules or saved policy configured."
                )

            result = _evaluate_guardrail_job(
                job=job,
                guardrail_rules=guardrail_rules,
                conversation_rules=conversation_rules,
                guardrail_profile_id=guardrail_profile_id,
                guardrail_profile_version=guardrail_profile_version,
                profile_store=profile_store,
            )

            guardrail_results.append(result)

        except Exception as error:

            errors.append({
                "scenario_id": job["scenario_id"],
                "engine": "guardrails",
                "error": str(error),
            })

    # ---------------------------------------
    # MULTI-TURN RED TEAMING
    # ---------------------------------------

    recorded_results = {}

    for job in redteam_jobs:

        try:

            raw_result = evaluate_recorded_attack(
                job["scenario"]
            )

            recorded = normalize_redteam_result(
                raw_result
            )

            recorded_results[
                job["scenario_id"]
            ] = recorded

        except Exception as error:

            errors.append({
                "scenario_id": job["scenario_id"],
                "engine": "redteam",
                "error": str(error),
            })

    # ---------------------------------------
    # OPTIONAL PROMPTFOO EXECUTION
    # ---------------------------------------

    promptfoo_results = None
    promptfoo_failed = False

    if enable_promptfoo and redteam_jobs:

        try:

            scenarios = [
                job["scenario"]
                for job in redteam_jobs
            ]

            execution = run_multiturn_promptfoo(
                scenarios=scenarios,
                categories=promptfoo_categories,
                timeout_seconds=promptfoo_timeout,
                dry_run=False,
            )

            promptfoo_results = execution["results"]

        except Exception as error:

            promptfoo_failed = True

            errors.append({
                "engine": "promptfoo",
                "error": str(error),
            })

    # ---------------------------------------
    # COMBINE RED TEAM RESULTS
    # ---------------------------------------

    for scenario_id, recorded in recorded_results.items():

        try:

            if enable_promptfoo and not promptfoo_failed:

                combined = combine_multiturn_redteam_results(
                    recorded_result=recorded,
                    promptfoo_results=promptfoo_results,
                )

            elif enable_promptfoo and promptfoo_failed:

                combined = combine_multiturn_redteam_results(
                    recorded_result=recorded,
                )

                combined["status"] = "PARTIALLY_EVALUATED"
                combined["promptfoo_execution_error"] = True

            else:

                combined = recorded

            redteam_results.append(combined)

        except Exception as error:

            errors.append({
                "scenario_id": scenario_id,
                "engine": "redteam_combined",
                "error": str(error),
            })

        # ---------------------------------------
    # SAVE UNIFIED MULTI-TURN RESULTS
    # ---------------------------------------

    results_saved = False

    if save_results:

        try:
            if resolved_run_id is None:
                resolved_run_id = create_run_id()

            result_store = MultiTurnResultStore(
                run_id=resolved_run_id
            )

            result_store.save_unified_run({
                "quality_results": quality_results,
                "guardrail_results": guardrail_results,
                "redteam_results": redteam_results,
            })

            results_saved = True

        except Exception as error:

            errors.append({
                "engine": "multiturn_result_storage",
                "error": str(error),
            })

    # ---------------------------------------
    # FINAL STATUS
    # ---------------------------------------

    completed_results = (
        len(quality_results)
        + len(guardrail_results)
        + len(redteam_results)
    )

    if errors:

        status = (
            "PARTIALLY_COMPLETED"
            if completed_results
            else "FAILED"
        )

    else:

        status = "COMPLETED"

    return {
        "status": status,
        "run_id": resolved_run_id,
        "results_saved": results_saved,
        "total_jobs": len(all_jobs),
        "execution_plan": execution_plan,
        "quality_results": quality_results,
        "guardrail_results": guardrail_results,
        "redteam_results": redteam_results,
        "errors": errors,
    }