import math
import time
from datetime import datetime

import numpy as np
import pandas as pd
from deepeval.test_case import LLMTestCase

from core.run_store import RunStore
from evaluation.metrics.factory import create_metric
from providers.judge_factory import create_judge


# =========================================================
# TEXT HELPERS
# =========================================================

def text_or_empty(
    value,
) -> str:
    if value is None:
        return ""

    if (
        isinstance(value, float)
        and math.isnan(value)
    ):
        return ""

    return str(value).strip()


# =========================================================
# TEST CASE
# =========================================================

def build_test_case(
    row: pd.Series,
) -> LLMTestCase:
    reference_context = text_or_empty(
        row.get(
            "reference_context",
            "",
        )
    )

    context = (
        [reference_context]
        if reference_context
        else None
    )

    return LLMTestCase(
        input=text_or_empty(
            row.get(
                "question"
            )
        ),
        actual_output=text_or_empty(
            row.get(
                "actual_output"
            )
        ),
        expected_output=text_or_empty(
            row.get(
                "expected_output"
            )
        ),
        context=context,
    )


# =========================================================
# METRIC APPLICABILITY
# =========================================================

def metric_is_applicable(
    metric_name: str,
    row: pd.Series,
    metric_config: dict,
) -> tuple[bool, str | None]:
    required_fields = (
        metric_config.get(
            "required_fields",
            [],
        )
    )

    field_mapping = {
        "input": "question",
        "actual_output": "actual_output",
        "expected_output": "expected_output",
        "context": "reference_context",
    }

    missing_fields = []

    for required_field in required_fields:
        csv_field = field_mapping.get(
            required_field
        )

        if not csv_field:
            continue

        value = text_or_empty(
            row.get(
                csv_field,
                "",
            )
        )

        if not value:
            missing_fields.append(
                csv_field
            )

    if missing_fields:
        reason = (
            f"Metric '{metric_name}' does not "
            "apply because required data is "
            "missing: "
            + ", ".join(
                missing_fields
            )
        )

        return False, reason

    return True, None


# =========================================================
# PROVIDER NORMALIZATION
# =========================================================

def normalize_judge_provider(
    provider: str,
) -> str:
    normalized = (
        str(provider)
        .strip()
        .lower()
    )

    aliases = {
        "copilot":
            "GitHub Copilot CLI",

        "copilot cli":
            "GitHub Copilot CLI",

        "github copilot cli":
            "GitHub Copilot CLI",

        "gemini":
            "Gemini",

        "groq":
            "Groq",
    }

    return aliases.get(
        normalized,
        provider,
    )


# =========================================================
# USAGE EXTRACTION
# =========================================================

def extract_usage(
    judge,
    judge_provider: str,
    duration_ms: int | None = None,
) -> dict:
    """
    Normalize usage metadata from Copilot, Gemini and Groq
    into the existing raw-result schema.

    Copilot usage shape:
        tokenDetails
        currentModel
        totalPremiumRequestCost
        totalUserRequests
        totalApiDurationMs

    Gemini/Groq adapter shape:
        input_tokens
        output_tokens
        total_tokens
    """

    usage = getattr(
        judge,
        "last_usage",
        {},
    ) or {}

    provider_name = (
        normalize_judge_provider(
            judge_provider
        )
    )

    # =====================================================
    # COPILOT USAGE
    # =====================================================

    if (
        provider_name
        == "GitHub Copilot CLI"
    ):
        token_details = usage.get(
            "tokenDetails",
            {},
        ) or {}

        return {
            "routed_model": usage.get(
                "currentModel"
            )
            or judge.get_model_name(),

            "premium_request_cost":
                usage.get(
                    "totalPremiumRequestCost",
                    0,
                )
                or 0,

            "user_requests":
                usage.get(
                    "totalUserRequests",
                    0,
                )
                or 0,

            "input_tokens": (
                token_details
                .get(
                    "input",
                    {},
                )
                .get(
                    "tokenCount"
                )
            ),

            "output_tokens": (
                token_details
                .get(
                    "output",
                    {},
                )
                .get(
                    "tokenCount"
                )
            ),

            "cache_read_tokens": (
                token_details
                .get(
                    "cache_read",
                    {},
                )
                .get(
                    "tokenCount"
                )
            ),

            "duration_ms": (
                usage.get(
                    "totalApiDurationMs"
                )
                or duration_ms
            ),
        }

    # =====================================================
    # GEMINI / GROQ USAGE
    # =====================================================

    return {
        "routed_model":
            judge.get_model_name(),

        # Premium requests apply to Copilot.
        # API-provider monetary cost can be added later
        # using provider-specific pricing.
        "premium_request_cost": 0,

        "user_requests": 1,

        "input_tokens":
            usage.get(
                "input_tokens"
            ),

        "output_tokens":
            usage.get(
                "output_tokens"
            ),

        "cache_read_tokens":
            usage.get(
                "cache_read_tokens",
                0,
            )
            or 0,

        "duration_ms": duration_ms,
    }


# =========================================================
# ONE METRIC REPETITION
# =========================================================

def execute_repetition(
    run_id: str,
    row: pd.Series,
    metric_name: str,
    metric_config: dict,
    repetition: int,
    judge_provider: str = "GitHub Copilot CLI",
    judge_model: str | None = None,
) -> dict:
    threshold = float(
        metric_config[
            "threshold"
        ]
    )

    provider_name = (
        normalize_judge_provider(
            judge_provider
        )
    )

    applicable, not_applicable_reason = (
        metric_is_applicable(
            metric_name=metric_name,
            row=row,
            metric_config=metric_config,
        )
    )

    base_result = {
        "run_id": run_id,

        "timestamp": (
            datetime.now().isoformat(
                timespec="seconds"
            )
        ),

        "test_id": text_or_empty(
            row.get(
                "id"
            )
        ),

        "test_type": text_or_empty(
            row.get(
                "test_type"
            )
        ),

        "metric": metric_name,

        "repetition": repetition,

        "threshold": threshold,

        "judge_provider":
            provider_name,
    }

    # =====================================================
    # NOT APPLICABLE
    # =====================================================

    if not applicable:
        return {
            **base_result,

            "status":
                "NOT_APPLICABLE",

            "score":
                None,

            "passed":
                None,

            "reason":
                not_applicable_reason,

            "error":
                None,

            "routed_model":
                judge_model,

            "premium_request_cost":
                0,

            "user_requests":
                0,

            "input_tokens":
                None,

            "output_tokens":
                None,

            "cache_read_tokens":
                None,

            "duration_ms":
                None,
        }

    # =====================================================
    # CREATE SELECTED JUDGE
    # =====================================================

    judge = create_judge(
        provider=provider_name,
        model_name=judge_model,
    )

    started_at = time.perf_counter()

    try:
        test_case = build_test_case(
            row
        )

        metric = create_metric(
            name=metric_name,
            config=metric_config,
            model=judge,
        )

        metric.measure(
            test_case
        )

        score = (
            float(
                metric.score
            )
            if metric.score is not None
            else None
        )

        if score is None:
            raise RuntimeError(
                "DeepEval returned no score."
            )

        duration_ms = int(
            (
                time.perf_counter()
                - started_at
            )
            * 1000
        )

        usage_data = extract_usage(
            judge=judge,
            judge_provider=(
                provider_name
            ),
            duration_ms=duration_ms,
        )

        return {
            **base_result,

            "status":
                "EVALUATED",

            "score":
                score,

            "passed":
                score >= threshold,

            "reason":
                metric.reason,

            "error":
                None,

            **usage_data,
        }

    except Exception as error:
        duration_ms = int(
            (
                time.perf_counter()
                - started_at
            )
            * 1000
        )

        usage_data = extract_usage(
            judge=judge,
            judge_provider=(
                provider_name
            ),
            duration_ms=duration_ms,
        )

        return {
            **base_result,

            "status":
                "NOT_EVALUATED",

            "score":
                None,

            "passed":
                None,

            "reason":
                None,

            "error": (
                f"{type(error).__name__}: "
                f"{error}"
            ),

            **usage_data,
        }


# =========================================================
# RUN EVALUATION
# =========================================================

def run_evaluation(
    dataframe: pd.DataFrame,
    metric_config_by_test: dict,
    metric_settings: dict,
    repetitions: int = 1,
    aggregation_method: str = "Mean",
    instability_threshold: float = 0.15,
    existing_run_id: str | None = None,
    progress_callback=None,
    judge_provider: str = "GitHub Copilot CLI",
    judge_model: str | None = None,
    retry_not_evaluated: bool = False,
) -> tuple[
    str,
    pd.DataFrame,
    pd.DataFrame,
]:
    """
    Run DeepEval using the selected judge provider.

    Supported judges:
    - GitHub Copilot CLI
    - Gemini
    - Groq
    """

    provider_name = (
        normalize_judge_provider(
            judge_provider
        )
    )

    # Validate judge configuration before starting
    # and obtain the actual configured model name.
    judge_probe = create_judge(
        provider=provider_name,
        model_name=judge_model,
    )

    configured_model = (
        judge_probe.get_model_name()
    )

    run_store = RunStore(
        run_id=existing_run_id
    )

    run_store.save_dataset(
        dataframe
    )

    run_store.save_config(
        {
            "run_id":
                run_store.run_id,

            "repetitions":
                repetitions,

            "aggregation_method":
                aggregation_method,

            "instability_threshold":
                instability_threshold,

            "metric_config_by_test":
                metric_config_by_test,

            "metric_settings":
                metric_settings,

            "judge_provider":
                provider_name,

            "judge_model":
                configured_model,

            # Maintained for compatibility with
            # existing reports/run-history code.
            "judge": (
                f"{provider_name} / "
                f"{configured_model}"
            ),
        }
    )

    if retry_not_evaluated:
        run_store.remove_not_evaluated_rows()

    completed = (
        run_store.completed_repetitions(
            retry_not_evaluated=(
                retry_not_evaluated
            )
        )
    )

    planned_jobs = []

    for _, row in (
        dataframe.iterrows()
    ):
        test_id = text_or_empty(
            row.get(
                "id"
            )
        )

        selected_metrics = (
            metric_config_by_test.get(
                test_id,
                [],
            )
        )

        for metric_name in (
            selected_metrics
        ):
            config = metric_settings.get(
                metric_name
            )

            if not config:
                continue

            if not config.get(
                "enabled",
                True,
            ):
                continue

            for repetition in range(
                1,
                repetitions + 1,
            ):
                job_key = (
                    test_id,
                    metric_name,
                    repetition,
                )

                if job_key in completed:
                    continue

                planned_jobs.append(
                    (
                        row,
                        metric_name,
                        config,
                        repetition,
                    )
                )

    total_jobs = len(
        planned_jobs
    )

    for job_number, job in enumerate(
        planned_jobs,
        start=1,
    ):
        (
            row,
            metric_name,
            config,
            repetition,
        ) = job

        result = execute_repetition(
            run_id=run_store.run_id,
            row=row,
            metric_name=metric_name,
            metric_config=config,
            repetition=repetition,
            judge_provider=(
                provider_name
            ),
            judge_model=(
                configured_model
            ),
        )

        run_store.append_raw_result(
            result
        )

        if progress_callback:
            progress_callback(
                job_number,
                total_jobs,
                result,
            )

    raw_results = (
        run_store.load_raw_results()
    )

    aggregated_results = (
        aggregate_results(
            raw_results=raw_results,
            aggregation_method=(
                aggregation_method
            ),
            instability_threshold=(
                instability_threshold
            ),
            requested_runs=(
                repetitions
            ),
        )
    )

    run_store.save_aggregated_results(
        aggregated_results
    )

    return (
        run_store.run_id,
        raw_results,
        aggregated_results,
    )


# =========================================================
# SCORE AGGREGATION
# =========================================================

def aggregate_score(
    scores: list[float],
    method: str,
    threshold: float,
) -> tuple[float, bool]:
    normalized_method = (
        method
        .strip()
        .lower()
    )

    if normalized_method == "median":
        final_score = float(
            np.median(
                scores
            )
        )

        return (
            final_score,
            final_score >= threshold,
        )

    if normalized_method == "minimum":
        final_score = float(
            np.min(
                scores
            )
        )

        return (
            final_score,
            final_score >= threshold,
        )

    if (
        normalized_method
        == "majority pass"
    ):
        pass_count = sum(
            score >= threshold
            for score in scores
        )

        passed = (
            pass_count
            > len(scores) / 2
        )

        final_score = float(
            np.mean(
                scores
            )
        )

        return (
            final_score,
            passed,
        )

    if (
        normalized_method
        == "all runs pass"
    ):
        passed = all(
            score >= threshold
            for score in scores
        )

        final_score = float(
            np.mean(
                scores
            )
        )

        return (
            final_score,
            passed,
        )

    final_score = float(
        np.mean(
            scores
        )
    )

    return (
        final_score,
        final_score >= threshold,
    )


# =========================================================
# AGGREGATED RESULTS
# =========================================================

def aggregate_results(
    raw_results: pd.DataFrame,
    aggregation_method: str,
    instability_threshold: float,
    requested_runs: int,
) -> pd.DataFrame:
    if raw_results.empty:
        return pd.DataFrame()

    aggregated_rows = []

    group_columns = [
        "test_id",
        "metric",
    ]

    # Normally one run contains one judge. Including the
    # provider in grouping protects resumed/migrated runs
    # from mixing results produced by different judges.
    if (
        "judge_provider"
        in raw_results.columns
    ):
        group_columns.append(
            "judge_provider"
        )

    grouped = raw_results.groupby(
        group_columns,
        dropna=False,
    )

    for group_key, group in grouped:
        if isinstance(
            group_key,
            tuple,
        ):
            test_id = group_key[0]
            metric_name = group_key[1]

            group_judge_provider = (
                group_key[2]
                if len(group_key) > 2
                else ""
            )

        else:
            test_id = group_key
            metric_name = ""
            group_judge_provider = ""

        threshold = float(
            group[
                "threshold"
            ].iloc[0]
        )

        evaluated = group[
            group["status"]
            == "EVALUATED"
        ].copy()

        not_evaluated = group[
            group["status"]
            == "NOT_EVALUATED"
        ].copy()

        not_applicable = group[
            group["status"]
            == "NOT_APPLICABLE"
        ].copy()

        scores = (
            pd.to_numeric(
                evaluated["score"],
                errors="coerce",
            )
            .dropna()
            .astype(float)
            .tolist()
        )

        if scores:
            (
                final_score,
                final_passed,
            ) = aggregate_score(
                scores=scores,
                method=(
                    aggregation_method
                ),
                threshold=threshold,
            )

            mean_score = float(
                np.mean(
                    scores
                )
            )

            median_score = float(
                np.median(
                    scores
                )
            )

            minimum_score = float(
                np.min(
                    scores
                )
            )

            maximum_score = float(
                np.max(
                    scores
                )
            )

            standard_deviation = (
                float(
                    np.std(
                        scores
                    )
                )
                if len(scores) > 1
                else 0.0
            )

            unstable = (
                standard_deviation
                > instability_threshold
            )

            status = (
                "PASS"
                if final_passed
                else "FAIL"
            )

        elif (
            len(not_applicable)
            == len(group)
        ):
            final_score = None
            final_passed = None
            mean_score = None
            median_score = None
            minimum_score = None
            maximum_score = None
            standard_deviation = None
            unstable = False
            status = "NOT_APPLICABLE"

        else:
            final_score = None
            final_passed = None
            mean_score = None
            median_score = None
            minimum_score = None
            maximum_score = None
            standard_deviation = None
            unstable = False
            status = "NOT_EVALUATED"

        reasons = [
            str(value)
            for value
            in evaluated[
                "reason"
            ]
            .dropna()
            .tolist()
            if str(value).strip()
        ]

        errors = [
            str(value)
            for value
            in not_evaluated[
                "error"
            ]
            .dropna()
            .tolist()
            if str(value).strip()
        ]

        routed_models = []

        if (
            "routed_model"
            in group.columns
        ):
            routed_models = sorted(
                {
                    str(value)
                    for value
                    in group[
                        "routed_model"
                    ]
                    .dropna()
                    .tolist()
                    if str(value).strip()
                }
            )

        premium_cost = 0.0

        if (
            "premium_request_cost"
            in group.columns
        ):
            premium_cost = (
                pd.to_numeric(
                    group[
                        "premium_request_cost"
                    ],
                    errors="coerce",
                )
                .fillna(0)
                .sum()
            )

        input_tokens = _sum_numeric_column(
            group,
            "input_tokens",
        )

        output_tokens = _sum_numeric_column(
            group,
            "output_tokens",
        )

        user_requests = _sum_numeric_column(
            group,
            "user_requests",
        )

        duration_ms = _sum_numeric_column(
            group,
            "duration_ms",
        )

        aggregated_rows.append(
            {
                "test_id":
                    test_id,

                "metric":
                    metric_name,

                "judge_provider":
                    group_judge_provider,

                "status":
                    status,

                "final_score":
                    final_score,

                "passed":
                    final_passed,

                "threshold":
                    threshold,

                "aggregation":
                    aggregation_method,

                "mean":
                    mean_score,

                "median":
                    median_score,

                "minimum":
                    minimum_score,

                "maximum":
                    maximum_score,

                "standard_deviation":
                    standard_deviation,

                "unstable":
                    unstable,

                "successful_runs":
                    len(scores),

                "requested_runs":
                    requested_runs,

                "error_count":
                    len(
                        not_evaluated
                    ),

                "not_applicable_count":
                    len(
                        not_applicable
                    ),

                "reasons":
                    " | ".join(
                        reasons
                    ),

                "errors":
                    " | ".join(
                        errors
                    ),

                "routed_models":
                    ", ".join(
                        routed_models
                    ),

                "premium_request_cost":
                    float(
                        premium_cost
                    ),

                "user_requests":
                    user_requests,

                "input_tokens":
                    input_tokens,

                "output_tokens":
                    output_tokens,

                "duration_ms":
                    duration_ms,
            }
        )

    return pd.DataFrame(
        aggregated_rows
    )


# =========================================================
# NUMERIC SUM HELPER
# =========================================================

def _sum_numeric_column(
    dataframe: pd.DataFrame,
    column: str,
):
    if column not in dataframe.columns:
        return 0

    return float(
        pd.to_numeric(
            dataframe[column],
            errors="coerce",
        )
        .fillna(0)
        .sum()
    )