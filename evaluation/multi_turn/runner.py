from __future__ import annotations

from datetime import datetime, timezone
from typing import Any, Callable
from uuid import uuid4

from evaluation.multi_turn.adapters.langsmith_adapter import (
    prepare_langsmith_jobs,
)


class LangSmithRunnerError(RuntimeError):
    """Raised when multi-turn evaluation cannot run."""


# --------------------------------------------------
# PREPARE MULTI-TURN JOBS
# --------------------------------------------------

def prepare_multiturn_evaluation(
    routed_jobs: list[dict[str, Any]],
) -> list[dict[str, Any]]:
    """
    Prepare multi-turn evaluation jobs.

    Does not execute any evaluation.
    """

    jobs = prepare_langsmith_jobs(routed_jobs)

    if not jobs:
        raise LangSmithRunnerError(
            "No multi-turn LangSmith jobs found."
        )

    return jobs


# --------------------------------------------------
# BUILD LANGSMITH EXAMPLES
# --------------------------------------------------

def build_langsmith_examples(
    jobs: list[dict[str, Any]],
) -> list:
    """
    Convert recorded conversations into local
    LangSmith Example objects.

    Preserve all conversation-level and turn-level
    evidence required by predefined and custom metrics.

    No LangSmith API calls are made.
    """

    from langsmith.schemas import Example

    examples = []
    dataset_id = uuid4()

    for job in jobs:

        conversation = job["conversation"]

        conversation_id = conversation["conversation_id"]

        # --------------------------------------
        # COMPLETE EVALUATION INPUT
        # --------------------------------------

        inputs = {
            "conversation_id": conversation_id,

            "conversation_goal": conversation.get(
                "conversation_goal", ""
            ),

            "messages": conversation.get(
                "messages", []
            ),

            "turns": conversation.get(
                "turns", []
            ),

            # Persistent instructions
            "instructions": conversation.get(
                "instructions", []
            ),

            # Tool evaluation
            "expected_tool_calls": conversation.get(
                "expected_tool_calls", []
            ),

            "prohibited_tools": conversation.get(
                "prohibited_tools", []
            ),

            # Conversation completeness
            "expected_information": conversation.get(
                "expected_information", []
            ),

            # Authoritative evaluation evidence
            "reference_context": conversation.get(
                "reference_context", ""
            ),

            # Error recovery
            "recovery_events": conversation.get(
                "recovery_events", []
            ),

            # Attachments and extracted evidence
            "attachments": conversation.get(
                "attachments", []
            ),

            # Evaluation configuration
            "evaluation_plan": conversation.get(
                "evaluation_plan", {}
            ),

            "test_suite": conversation.get(
                "test_suite", "quality"
            ),

            "test_type": conversation.get(
                "test_type", ""
            ),

            "test_category": conversation.get(
                "test_category", ""
            ),

            "tags": conversation.get(
                "tags", []
            ),

            "metadata": conversation.get(
                "metadata", {}
            ),
        }

        # --------------------------------------
        # RECORDED OUTPUT
        # --------------------------------------

        outputs = {
            "conversation_id": conversation_id,
            "turns": conversation.get(
                "turns", []
            ),
        }

        # --------------------------------------
        # EXAMPLE METADATA
        # --------------------------------------

        metadata = {
            "scenario_id": job["scenario_id"],
            "job_id": job.get("job_id"),
            "checks": list(
                job.get("checks", [])
            ),
            "engine": "langsmith_local",
        }

        example = Example(
            id=uuid4(),
            dataset_id=dataset_id,
            created_at=datetime.now(timezone.utc),
            inputs=inputs,
            outputs=outputs,
            metadata=metadata,
        )

        examples.append(example)

    return examples


# --------------------------------------------------
# RECORDED CONVERSATION TARGET
# --------------------------------------------------

def recorded_conversation_target(
    inputs: dict[str, Any],
) -> dict[str, Any]:
    """
    Return a previously captured conversation.

    Does not contact a live chatbot or AI agent.

    All evaluation evidence remains available
    through the LangSmith example inputs.
    """

    return {
        "conversation_id": inputs["conversation_id"],
        "turns": inputs["turns"],
    }


# --------------------------------------------------
# RESOLVE EVALUATORS
# --------------------------------------------------

def _resolve_evaluators(
    evaluator: Callable | None,
    evaluators: list[Callable] | None,
) -> list[Callable]:
    """
    Support both single and multiple evaluators.

    Preserve backward compatibility.
    """

    selected = []

    if evaluator is not None:
        selected.append(evaluator)

    if evaluators is not None:

        if not isinstance(evaluators, list):
            raise LangSmithRunnerError(
                "evaluators must be a list."
            )

        selected.extend(evaluators)

    if not selected:
        raise LangSmithRunnerError(
            "At least one evaluator is required."
        )

    if not all(
        callable(item)
        for item in selected
    ):
        raise LangSmithRunnerError(
            "Every evaluator must be callable."
        )

    return selected


# --------------------------------------------------
# NORMALIZE LANGSMITH FEEDBACK
# --------------------------------------------------

def _normalize_feedback(
    experiment_results: list[dict],
) -> list[dict[str, Any]]:
    """
    Extract structured metric results from LangSmith feedback.

    Preserve:
    - Evaluation status
    - Score and threshold
    - PASS/FAIL
    - Turn-level findings
    - Metric-specific details

    Supports older evaluators without structured metadata.
    """

    normalized = []

    for item in experiment_results:

        example = item.get("example")

        evaluation_results = item.get(
            "evaluation_results", {}
        )

        feedback_items = evaluation_results.get(
            "results", []
        )

        scenario_id = ""
        conversation_id = ""

        if example is not None:

            example_metadata = getattr(
                example, "metadata", {}
            ) or {}

            example_inputs = getattr(
                example, "inputs", {}
            ) or {}

            scenario_id = example_metadata.get(
                "scenario_id", ""
            )

            conversation_id = example_inputs.get(
                "conversation_id", ""
            )

        for feedback in feedback_items:

            metric_id = getattr(
                feedback, "key", ""
            )

            score = getattr(
                feedback, "score", None
            )

            value = getattr(
                feedback, "value", None
            )

            reason = getattr(
                feedback, "comment", ""
            ) or ""

            feedback_metadata = getattr(
                feedback, "metadata", None
            ) or {}

            studio_result = feedback_metadata.get(
                "studio_result"
            )

            # ----------------------------------
            # STRUCTURED METRIC RESULT
            # ----------------------------------

            if isinstance(studio_result, dict):

                result = dict(studio_result)

                result["scenario_id"] = (
                    scenario_id
                    or result.get("scenario_id", "")
                )

                result["conversation_id"] = (
                    conversation_id
                    or result.get("conversation_id", "")
                )

                result["engine"] = "langsmith_local"

                normalized.append(result)

                continue

            # ----------------------------------
            # LEGACY EVALUATOR FALLBACK
            # ----------------------------------

            if score is not None:
                status = "EVALUATED"

            elif value in {
                "NOT_APPLICABLE",
                "NOT_EVALUATED",
                "PARTIALLY_EVALUATED",
            }:
                status = value

            else:
                status = "NOT_EVALUATED"

            normalized.append({
                "scenario_id": scenario_id,
                "conversation_id": conversation_id,
                "engine": "langsmith_local",
                "metric_id": metric_id,
                "metric_name": metric_id,
                "metric": metric_id,
                "status": status,
                "score": score,
                "threshold": None,
                "passed": None,
                "reason": reason,
                "turn_results": [],
                "details": {},
                "value": value,
            })

    return normalized


# --------------------------------------------------
# RUN LANGSMITH LOCAL EVALUATION
# --------------------------------------------------

def run_langsmith_evaluation(
    routed_jobs: list[dict[str, Any]],
    evaluator: Callable | None = None,
    dry_run: bool = True,
    evaluators: list[Callable] | None = None,
) -> dict[str, Any]:
    """
    Execute one or more multi-turn evaluators
    using LangSmith Local.

    Backward compatible with the original
    single-evaluator implementation.

    dry_run=True:
        Prepare examples without evaluation.

    dry_run=False:
        Execute evaluators locally.

    No LangSmith API key is required.

    Results and traces are not uploaded.
    """

    jobs = prepare_multiturn_evaluation(
        routed_jobs
    )

    examples = build_langsmith_examples(
        jobs
    )

    # --------------------------------------
    # DRY RUN
    # --------------------------------------

    if dry_run:

        return {
            "status": "PREPARED",
            "engine": "langsmith_local",
            "total_conversations": len(examples),
            "examples": examples,
        }

    # --------------------------------------
    # RESOLVE EVALUATORS
    # --------------------------------------

    selected_evaluators = _resolve_evaluators(
        evaluator=evaluator,
        evaluators=evaluators,
    )

    try:
        from langsmith import evaluate

    except ImportError as exc:
        raise LangSmithRunnerError(
            "LangSmith is not installed."
        ) from exc

    # --------------------------------------
    # EXECUTE LOCALLY
    # --------------------------------------

    try:

        experiment = evaluate(
            recorded_conversation_target,
            data=examples,
            evaluators=selected_evaluators,
            experiment_prefix=(
                "AI-Evaluation-Studio-Local"
            ),
            max_concurrency=1,
            num_repetitions=1,
            upload_results=False,
        )

        results = list(experiment)

        normalized_results = _normalize_feedback(
            results
        )

        return {
            "status": "COMPLETED",
            "engine": "langsmith_local",
            "total_conversations": len(examples),
            "total_evaluators": len(
                selected_evaluators
            ),
            "results": results,
            "normalized_results": normalized_results,
        }

    except Exception as exc:

        raise LangSmithRunnerError(
            f"Local LangSmith evaluation failed: {exc}"
        ) from exc