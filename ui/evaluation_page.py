from __future__ import annotations

import os
from copy import deepcopy

import pandas as pd
import streamlit as st

from core.router import ALL_METRICS, get_metrics_for_cases, recommend_metrics
from core.run_store import RunStore, discover_runs
from core.unified_history import load_unified_history
from evaluation.custom.metric_registry import CustomMetricRegistry
from evaluation.custom.metric_schema import VALID_REQUIRED_FIELDS
from evaluation.custom.metric_store import CustomMetricStore
from evaluation.custom.result_adapter import combine_single_turn_results
from evaluation.custom.result_store import CustomMetricResultStore
from evaluation.custom.single_turn_runner import run_single_turn_custom_metrics
from evaluation.metrics.catalog import METRIC_CATALOG
from ui.components import status_table
from ui.evaluation_workflow import render_evaluation_workflow
from ui.metric_thresholds import render_pass_scores
from ui.state import open_run, selected_dataset

# Optional session keys that declare which provider produced the responses.
# The judge-independence check reads them, together with an optional
# "actual_output_provider" column in the dataset, so a provider is never
# allowed to judge its own answers.
EVALUATION_OVERRIDE_KEY = "evaluation_dataset_override"
TARGET_PROVIDER_KEY = "response_target_provider"
JUDGE_PROVIDERS = ["GitHub Copilot CLI", "Gemini", "Groq"]
DEFAULT_JUDGE_PROVIDER = "GitHub Copilot CLI"
DEFAULT_GEMINI_MODEL = "gemini-3.1-flash-lite"
DEFAULT_GROQ_MODEL = "allam-2-7b"


def _get_metric_settings() -> dict:
    """Return built-in and custom settings without losing either."""

    current = st.session_state.get("metric_settings")
    if not isinstance(current, dict):
        current = {}
    merged = deepcopy(METRIC_CATALOG)
    merged.update(deepcopy(current))
    st.session_state.metric_settings = merged
    return merged


def _available_metric_names(metric_settings: dict | None = None) -> list[str]:
    metric_settings = metric_settings or _get_metric_settings()
    names: list[str] = []
    for name in [*ALL_METRICS, *metric_settings.keys()]:
        if name in metric_settings and name not in names:
            names.append(name)
    return names


def _generated_response_providers(dataframe: pd.DataFrame | None) -> set[str]:
    """Providers named in the dataset's actual_output_provider column."""

    if not isinstance(dataframe, pd.DataFrame) or dataframe.empty:
        return set()
    if "actual_output_provider" not in dataframe.columns:
        return set()
    values = {
        str(value).strip()
        for value in dataframe["actual_output_provider"].dropna()
        if str(value).strip() in {"Gemini", "Groq"}
    }
    return values


def _active_target_providers() -> set[str]:
    """Return every provider that produced responses in the active dataset."""

    dataset = st.session_state.get(EVALUATION_OVERRIDE_KEY)
    has_override = isinstance(dataset, pd.DataFrame) and not dataset.empty
    if not has_override:
        try:
            dataset = selected_dataset()
        except Exception:
            dataset = None
    providers = _generated_response_providers(dataset)
    if has_override:
        provider = str(st.session_state.get(TARGET_PROVIDER_KEY, "")).strip()
        if provider in {"Gemini", "Groq"}:
            providers.add(provider)
    return providers


def _allowed_judge_providers() -> list[str]:
    """Remove the response-producing provider from judge choices."""

    target_providers = _active_target_providers()
    return [
        provider for provider in JUDGE_PROVIDERS if provider not in target_providers
    ]


def _default_allowed_judge() -> str:
    allowed = _allowed_judge_providers()
    if DEFAULT_JUDGE_PROVIDER in allowed:
        return DEFAULT_JUDGE_PROVIDER
    return allowed[0]


def _synchronize_judge_state() -> None:
    """Keep widget and canonical judge state valid after target changes."""

    allowed = _allowed_judge_providers()
    fallback = _default_allowed_judge()
    canonical = st.session_state.get("judge_provider", fallback)
    widget = st.session_state.get("judge_provider_choice", canonical)
    if canonical not in allowed:
        canonical = fallback
    if widget not in allowed:
        widget = canonical
    st.session_state["judge_provider"] = canonical
    st.session_state["judge_provider_choice"] = widget


def _current_judge_config() -> tuple[str, str | None]:
    """Resolve a valid independent judge configuration."""

    _synchronize_judge_state()
    provider = st.session_state["judge_provider"]
    if provider == "GitHub Copilot CLI":
        return provider, None
    if provider == "Gemini":
        model = st.session_state.get(
            "gemini_judge_model",
            os.getenv("GEMINI_MODEL", DEFAULT_GEMINI_MODEL),
        )
        return provider, str(model).strip()
    model = st.session_state.get(
        "groq_judge_model",
        os.getenv("GROQ_MODEL", DEFAULT_GROQ_MODEL),
    )
    return provider, str(model).strip()


def _display_model(model: str | None) -> str:
    return model or "Fusion / Auto"


def _judge_is_independent(
    provider: str,
    dataframe: pd.DataFrame | None = None,
) -> bool:
    targets = _active_target_providers()
    targets.update(_generated_response_providers(dataframe))
    return provider not in targets


def quality_dataset() -> pd.DataFrame:
    """Return the quality cases selected on the Datasets page."""

    dataframe = selected_dataset()
    if dataframe is None or dataframe.empty:
        return pd.DataFrame()
    result = dataframe.copy()
    if "test_suite" in result.columns:
        suite = result["test_suite"].fillna("").astype(str).str.strip().str.lower()
        result = result[suite.eq("quality")].copy()
    return result


def _quality_metric_config(
    dataframe: pd.DataFrame,
    metric_config: dict,
    available_metrics: list[str] | None = None,
) -> dict:
    if dataframe is None or dataframe.empty or "id" not in dataframe:
        return {}
    valid_ids = set(dataframe["id"].astype(str))
    valid_metrics = set(available_metrics or _available_metric_names())
    return {
        str(test_id): [metric for metric in metrics if metric in valid_metrics]
        for test_id, metrics in metric_config.items()
        if str(test_id) in valid_ids
    }


def _show_quality_scope(dataframe: pd.DataFrame) -> None:
    full_selected = selected_dataset()
    if full_selected is None or full_selected.empty:
        return
    if "test_suite" not in full_selected.columns:
        st.caption(
            "This legacy dataset has no test_suite column. All selected cases "
            "are available to AI Evaluation."
        )
        return
    excluded = len(full_selected) - len(dataframe)
    st.info(
        f"AI Evaluation is using {len(dataframe)} quality case(s). "
        f"{excluded} selected guardrail/red-team case(s) are excluded from "
        "quality judging."
    )


def _initialize_state() -> None:
    if "gemini_judge_model" not in st.session_state:
        st.session_state.gemini_judge_model = os.getenv(
            "GEMINI_MODEL", DEFAULT_GEMINI_MODEL
        )
    if "groq_judge_model" not in st.session_state:
        st.session_state.groq_judge_model = os.getenv(
            "GROQ_MODEL", DEFAULT_GROQ_MODEL
        )
    _get_metric_settings()
    _synchronize_judge_state()






def render_evaluation_page() -> None:
    _initialize_state()
    render_evaluation_workflow(
        legacy_setup=_render_setup,
        legacy_run=_render_run,
        legacy_history=_render_run_history,
    )

def _available_custom_single_turn_metrics() -> dict[str, dict]:
    """Return enabled custom single-turn metrics."""

    registry = CustomMetricRegistry()

    metrics = registry.list_metrics(
        evaluation_mode="single_turn",
        enabled_only=True,
    )

    return {
        metric["metric_id"]: metric
        for metric in metrics
    }

def _render_setup() -> None:
    st.subheader("Evaluation setup")
    targets = _active_target_providers()
    allowed = _allowed_judge_providers()
    _synchronize_judge_state()

    st.subheader("Independent judge configuration")
    if targets:
        target_label = ", ".join(sorted(targets))
        st.info(
            f"{target_label} generated actual_output for the active dataset, so "
            "those providers cannot judge this dataset."
        )

    judge_column, model_column = st.columns(2)
    with judge_column:
        provider = st.selectbox(
            "LLM Judge",
            options=allowed,
            key="judge_provider_choice",
        )
        st.session_state["judge_provider"] = provider
    with model_column:
        if provider == "GitHub Copilot CLI":
            model = None
            st.text_input(
                "Model",
                value="Fusion / Auto",
                disabled=True,
                key="copilot_judge_model_display",
            )
        elif provider == "Gemini":
            model = st.text_input("Gemini Model", key="gemini_judge_model")
        else:
            model = st.text_input("Groq Model", key="groq_judge_model")

    c1, c2, c3 = st.columns(3)
    c1.metric("Framework", "DeepEval")
    c2.metric("Judge", provider)
    c3.metric("Model", _display_model(model))

    evaluation_type = st.selectbox(
        "Evaluation type",
        [
            "All",
            "Functional",
            "Factual",
            "Reasoning",
            "Unanswerable",
            "Hallucination",
            "Safety",
            "Instruction Following",
            "Multi-turn",
            "Custom",
        ],
        key="setup_evaluation_type",
    )
    st.session_state.evaluation_type = evaluation_type

    selected_df = quality_dataset()
    _show_quality_scope(selected_df)
    if selected_df.empty:
        st.warning(
            "No quality cases are selected. Open Datasets, upload a CSV that "
            "includes the chatbot responses (actual_output), and select the quality cases."
        )
        return

    required = {"id", "question", "expected_output", "actual_output"}
    missing_columns = sorted(required - set(selected_df.columns))
    if missing_columns:
        st.error("The active dataset is missing: " + ", ".join(missing_columns))
        return
    empty_actual = selected_df["actual_output"].fillna("").astype(str).str.strip().eq("")
    if empty_actual.any():
        st.error(
            f"{int(empty_actual.sum())} case(s) have no actual_output. Add the chatbot "
            "responses to the CSV and upload it again."
        )
        return

    metric_settings = _get_metric_settings()
    available_metrics = _available_metric_names(metric_settings)
    recommendations = get_metrics_for_cases(selected_df)
    selected_ids = selected_df["id"].astype(str).tolist()
    if evaluation_type != "All":
        normalized = evaluation_type.lower().replace(" ", "_").replace("-", "_")
        common = recommend_metrics(normalized)
        recommendations = {test_id: common for test_id in selected_ids}

    rows = []
    for _, row in selected_df.iterrows():
        test_id = str(row["id"])
        recommended = [
            metric
            for metric in recommendations.get(test_id, [])
            if metric in available_metrics
        ]
        rows.append(
            {
                "Test ID": test_id,
                "Test Type": row.get("test_type", ""),
                "Recommended Metrics": ", ".join(recommended),
            }
        )
    st.subheader("Smart metric recommendations")
    st.dataframe(pd.DataFrame(rows), hide_index=True, width="stretch")

    recommended_union: list[str] = []
    for metrics in recommendations.values():
        for metric in metrics:
            if metric in available_metrics and metric not in recommended_union:
                recommended_union.append(metric)
    if "setup_metrics" in st.session_state:
        st.session_state.setup_metrics = [
            metric
            for metric in st.session_state.setup_metrics
            if metric in available_metrics
        ]
    selected_metrics = st.multiselect(
        "Metrics available for this evaluation",
        options=available_metrics,
        default=recommended_union,
        key="setup_metrics",
    )

    st.subheader("Per-test metric overrides")
    metric_config: dict[str, list[str]] = {}
    previous = st.session_state.get("metric_config", {})
    for _, row in selected_df.iterrows():
        test_id = str(row["id"])
        recommended = [
            metric
            for metric in recommendations.get(test_id, [])
            if metric in selected_metrics
        ]
        defaults = [
            metric
            for metric in previous.get(test_id, recommended)
            if metric in selected_metrics
        ]
        widget_key = f"case_metrics_{test_id}"
        if widget_key in st.session_state:
            st.session_state[widget_key] = [
                metric
                for metric in st.session_state[widget_key]
                if metric in selected_metrics
            ]
        with st.expander(f"{test_id} · {row.get('test_type', '')}"):
            st.write(row["question"])
            metric_config[test_id] = st.multiselect(
                "Metrics",
                options=selected_metrics,
                default=defaults,
                key=widget_key,
            )
    st.session_state.metric_config = metric_config

    with st.expander("Advanced: pass score for each metric"):
        render_pass_scores()
        # ---------------------------------------
    # CUSTOM SINGLE-TURN METRICS
    # ---------------------------------------

    st.markdown("---")
    st.subheader("Custom Evaluation Metrics")

    custom_metrics = _available_custom_single_turn_metrics()

    if custom_metrics:
        metric_options = list(custom_metrics.keys())

        selected_custom = st.multiselect(
            "Select custom metrics",
            options=metric_options,
            format_func=lambda metric_id: (
                custom_metrics[metric_id]["name"]
            ),
            key="selected_custom_metrics",
        )

        st.session_state["custom_metric_ids"] = selected_custom

        for metric_id in selected_custom:
            metric = custom_metrics[metric_id]

            st.caption(
                f"{metric['name']} | "
                f"Threshold: {metric['threshold']:.2f}"
            )

    else:
        st.info(
            "No enabled custom single-turn metrics are available. "
            "Create one in Custom Metrics."
        )

        st.session_state["custom_metric_ids"] = []

    total = sum(len(metrics) for metrics in metric_config.values())
    c1, c2, c3 = st.columns(3)
    c1.metric("Quality cases", len(selected_df))
    c2.metric("Selected metrics", len(selected_metrics))
    c3.metric("Planned evaluations", total)


def _reset_metric(metric_name: str) -> None:
    if metric_name not in METRIC_CATALOG:
        return
    default = deepcopy(METRIC_CATALOG[metric_name])
    st.session_state.metric_settings[metric_name] = default
    st.session_state[f"studio_enabled_{metric_name}"] = default.get("enabled", True)
    st.session_state[f"studio_threshold_{metric_name}"] = default.get(
        "threshold", 0.70
    )
    st.session_state[f"studio_instructions_{metric_name}"] = default.get(
        "instructions", ""
    )

def _render_custom_metric_builder() -> None:
    """
    Create and manage user-defined evaluation metrics.

    Supports single-turn and multi-turn configurations.
    """

    st.markdown("---")
    st.subheader("Create Custom Metric")

    st.caption(
        "Define your own evaluation criteria without "
        "writing Python code."
    )

    store = CustomMetricStore()

    with st.form("custom_metric_creation_form"):

        metric_name = st.text_input(
            "Metric name",
            placeholder="Example: Response Clarity",
        )

        description = st.text_area(
            "Description",
            placeholder=(
                "Describe what this metric evaluates."
            ),
            height=80,
        )

        evaluation_mode = st.selectbox(
            "Evaluation mode",
            options=[
                "single_turn",
                "multi_turn",
            ],
            format_func=lambda value: (
                "Single-Turn"
                if value == "single_turn"
                else "Multi-Turn"
            ),
        )

        if evaluation_mode == "single_turn":

            evaluation_level = "response"

        else:

            evaluation_level = st.selectbox(
                "Evaluation level",
                options=[
                    "conversation",
                    "turn",
                ],
                format_func=lambda value: (
                    value.replace("_", " ").title()
                ),
            )

        instructions = st.text_area(
            "Evaluation instructions",
            placeholder=(
                "Example: Evaluate whether the chatbot "
                "response is clear, concise, and easy "
                "to understand."
            ),
            height=150,
        )

        required_options = sorted(
            VALID_REQUIRED_FIELDS[evaluation_mode]
        )

        default_fields = (
            ["input", "actual_output"]
            if evaluation_mode == "single_turn"
            else ["turns"]
        )

        required_fields = st.multiselect(
            "Required evaluation fields",
            options=required_options,
            default=default_fields,
        )

        threshold = st.slider(
            "Passing threshold",
            min_value=0.0,
            max_value=1.0,
            value=0.7,
            step=0.05,
        )

        enabled = st.checkbox(
            "Enable this metric",
            value=True,
        )

        submitted = st.form_submit_button(
            "Save Custom Metric",
            type="primary",
            width="stretch",
        )

    if submitted:

        config = {
            "name": metric_name,
            "description": description,
            "evaluation_mode": evaluation_mode,
            "evaluation_level": evaluation_level,
            "evaluation_method": "llm_judge",
            "instructions": instructions,
            "required_fields": required_fields,
            "threshold": threshold,
            "enabled": enabled,
        }

        try:

            saved = store.save_metric(config)

            st.success(
                f"Custom metric '{saved['name']}' "
                "saved successfully!"
            )

        except Exception as error:

            st.error(
                f"Unable to save metric: {error}"
            )

    st.markdown("---")
    st.subheader("Saved Custom Metrics")

    try:
        saved_metrics = store.list_metrics()

    except Exception as error:
        st.error(f"Unable to load custom metrics: {error}")
        return

    if not saved_metrics:

        st.info(
            "No custom metrics have been created yet."
        )

        return

    for metric in saved_metrics:

        metric_id = metric["metric_id"]

        with st.expander(
            f"{metric['name']} "
            f"({metric['evaluation_mode']})"
        ):

            st.write(
                metric.get("description", "")
            )

            st.write(
                "**Evaluation mode:**",
                metric["evaluation_mode"],
            )

            st.write(
                "**Evaluation level:**",
                metric["evaluation_level"],
            )

            st.write(
                "**Threshold:**",
                metric["threshold"],
            )

            st.write(
                "**Instructions:**"
            )

            st.code(
                metric["instructions"],
                language=None,
            )

            st.write(
                "**Required fields:**",
                ", ".join(
                    metric["required_fields"]
                ),
            )

            st.write(
                "**Enabled:**",
                metric["enabled"],
            )

            col1, col2, col3 = st.columns(3)

            with col1:

                if st.button(
                    "Duplicate",
                    key=f"duplicate_{metric_id}",
                ):

                    try:
                        store.duplicate_metric(metric_id)
                        st.rerun()

                    except Exception as error:
                        st.error(str(error))

            with col2:

                label = (
                    "Disable"
                    if metric["enabled"]
                    else "Enable"
                )

                if st.button(
                    label,
                    key=f"toggle_{metric_id}",
                ):

                    try:
                        store.set_enabled(
                            metric_id,
                            not metric["enabled"],
                        )

                        st.rerun()

                    except Exception as error:
                        st.error(str(error))

            with col3:

                if st.button("Delete", key=f"delete_{metric_id}"):
                    _confirm_metric_deletion(metric_id, metric["name"])


def _render_metric_studio() -> None:
    st.subheader("Metric Studio")
    st.caption(
        "Configure built-in or custom metric thresholds and judge instructions "
        "passed directly to DeepEval."
    )
    settings = _get_metric_settings()
    provider, model = _current_judge_config()
    enabled_count = sum(bool(config.get("enabled", True)) for config in settings.values())
    c1, c2, c3 = st.columns(3)
    c1.metric("Available metrics", len(settings))
    c2.metric("Enabled metrics", enabled_count)
    c3.metric("Judge", f"{provider} · {_display_model(model)}")

    for name, config in settings.items():
        with st.expander(name, expanded=name == "Correctness"):
            st.caption(config.get("description", "Custom DeepEval G-Eval metric."))
            enabled = st.checkbox(
                "Enabled",
                value=bool(config.get("enabled", True)),
                key=f"studio_enabled_{name}",
            )
            threshold = st.slider(
                "Passing threshold",
                0.0,
                1.0,
                float(config.get("threshold", 0.70)),
                0.05,
                key=f"studio_threshold_{name}",
            )
            instructions = st.text_area(
                "Evaluation instructions",
                value=str(config.get("instructions", "")),
                height=180,
                key=f"studio_instructions_{name}",
            )
            required_fields = config.get("required_fields", [])
            st.caption("Required fields: " + ", ".join(required_fields))
            settings[name]["enabled"] = enabled
            settings[name]["threshold"] = threshold
            settings[name]["instructions"] = instructions
            if name in METRIC_CATALOG:
                st.button(
                    "Reset to default",
                    key=f"reset_{name}",
                    on_click=_reset_metric,
                    args=(name,),
                )
            else:
                st.caption("Custom metric")
    st.session_state.metric_settings = settings
    _render_custom_metric_builder()


def _active_metric_count(metric_config: dict, metric_settings: dict) -> int:
    return sum(
        1
        for metrics in metric_config.values()
        for metric in metrics
        if metric_settings.get(metric, {}).get("enabled", True)
    )

def _run_selected_custom_metrics(
    dataframe: pd.DataFrame,
    metric_ids: list[str],
    run_id: str,
    judge_provider: str,
) -> pd.DataFrame:
    """
    Execute selected custom metrics and save their results
    under the existing DeepEval run ID.
    """

    if not metric_ids:
        return pd.DataFrame()

    if judge_provider != "GitHub Copilot CLI":
        raise ValueError(
            "Custom metric execution currently supports "
            "GitHub Copilot CLI. Other judge providers "
            "will be connected later."
        )

    from providers.copilot_cli import CopilotCLI

    client = CopilotCLI()

    test_cases = dataframe.to_dict(
        orient="records"
    )

    result = run_single_turn_custom_metrics(
        test_cases=test_cases,
        metric_ids=metric_ids,
        judge_generate=client.generate,
        registry=CustomMetricRegistry(),
    )

    custom_results = result["results"]

    normalized = combine_single_turn_results(
        custom_results=custom_results,
        judge_provider=judge_provider,
    )

    if not normalized.empty:
        store = CustomMetricResultStore(
            run_id=run_id
        )

        store.save_results(normalized)

    return normalized


def _render_run() -> None:
    st.subheader("Run evaluation")
    selected_df = quality_dataset()
    _show_quality_scope(selected_df)
    metric_settings = _get_metric_settings()
    metric_config = _quality_metric_config(
        selected_df,
        st.session_state.get("metric_config", {}),
        _available_metric_names(metric_settings),
    )
    provider, model = _current_judge_config()

    if not _judge_is_independent(provider, selected_df):
        st.error(
            f"Blocked: {provider} produced actual_output and cannot judge its own "
            "responses. Choose an independent judge."
        )
        return

    with st.expander("Advanced run options", expanded=False):
        st.caption("Defaults use one evaluation per metric. Repetitions help check score stability.")
        c1, c2, c3 = st.columns(3)
        with c1:
            repetitions = st.selectbox("Runs per metric", [1, 3, 5], key="run_repetitions")
        with c2:
            aggregation = st.selectbox(
                "Aggregation method",
                ["Mean", "Median", "Minimum", "Majority Pass", "All Runs Pass"],
                key="run_aggregation",
            )
        with c3:
            instability = st.number_input(
                "Instability threshold",
                min_value=0.0,
                max_value=1.0,
                value=0.15,
                step=0.05,
                key="run_instability_threshold",
            )

    active_metrics = _active_metric_count(metric_config, metric_settings)
    custom_metric_ids = st.session_state.get(
        "custom_metric_ids",
        [],
    )

    custom_metric_count = (
        len(custom_metric_ids) * len(selected_df)
    )
    jobs = (active_metrics + custom_metric_count) * repetitions
    st.subheader("Execution plan")
    p1, p2, p3, p4 = st.columns(4)
    p1.metric("Quality test cases", len(selected_df))
    p2.metric("Metric evaluations", active_metrics)
    p3.metric("Repetitions", repetitions)
    p4.metric("Planned judge calls", jobs)
    st.info(
        f"Framework: DeepEval · Judge: {provider} · Model: {_display_model(model)}"
    )

    can_run = not selected_df.empty and active_metrics > 0 and jobs > 0
    if selected_df.empty:
        st.warning("Select or generate at least one complete quality case.")
    elif "actual_output" not in selected_df:
        st.warning("The active dataset has no actual_output column.")
        can_run = False
    elif selected_df["actual_output"].fillna("").astype(str).str.strip().eq("").any():
        st.warning("Complete all missing actual_output values before evaluation.")
        can_run = False
    elif not metric_config:
        st.warning("Complete Setup before running an evaluation.")

    if not st.button(
        "Run evaluation",
        type="primary",
        width="stretch",
        disabled=not can_run,
        key="start_evaluation",
    ):
        return

    progress = st.progress(0.0)
    progress_text = st.empty()
    latest = st.empty()

    def update_progress(current, total, result):
        progress.progress(min(current / total if total else 1.0, 1.0))
        result_provider = result.get("judge_provider", "UNKNOWN")
        result_model = result.get("routed_model", "UNKNOWN")
        progress_text.write(
            f"Running {current}/{total}: {result['test_id']} · {result['metric']} · "
            f"run {result['repetition']} · judge={result_provider} · "
            f"model={result_model}"
        )
        score = result.get("score")
        score_text = f"{score:.2f}" if score is not None else "N/A"
        latest.info(
            f"{result.get('status', 'UNKNOWN')} · Score: {score_text} · "
            f"Judge: {result_provider}"
        )

    try:
        with st.spinner(f"DeepEval + {provider} evaluation in progress..."):
            from evaluation.engine import run_evaluation
            run_id, raw, aggregated = run_evaluation(
                dataframe=selected_df,
                metric_config_by_test=metric_config,
                metric_settings=metric_settings,
                repetitions=repetitions,
                aggregation_method=aggregation,
                instability_threshold=instability,
                judge_provider=provider,
                judge_model=model,
                progress_callback=update_progress,
            )
            custom_metric_ids = st.session_state.get(
                "custom_metric_ids",
                [],
            )

            custom_results = pd.DataFrame()

            if custom_metric_ids:

                custom_results = _run_selected_custom_metrics(
                    dataframe=selected_df,
                    metric_ids=custom_metric_ids,
                    run_id=run_id,
                    judge_provider=provider,
                )
            unified_results = combine_single_turn_results(
                deepeval_results=aggregated,
                custom_results=[],
                judge_provider=provider,
            )

            if not custom_results.empty:

                unified_results = pd.concat(
                    [
                        unified_results,
                        custom_results,
                    ],
                    ignore_index=True,
                )
                progress.progress(1.0)
        st.session_state.current_run_id = run_id
        st.session_state.raw_results = raw
        st.session_state.results = aggregated
        st.session_state["unified_single_turn_results"] = (unified_results)
        st.success(f"Run completed successfully: {run_id}")
        st.subheader("Unified Evaluation Results")
        if not unified_results.empty:

            st.dataframe(
                unified_results[
                    [
                        "test_id",
                        "metric",
                        "engine",
                        "score",
                        "threshold",
                        "status",
                        "reason",
                    ]
                ],
                hide_index=True,
                width="stretch",
            )
        _render_run_summary(aggregated, raw)
    except Exception as error:
        st.error("Evaluation run failed.")
        st.exception(error)


def _render_run_summary(aggregated: pd.DataFrame, raw: pd.DataFrame) -> None:
    if aggregated is None or aggregated.empty:
        return
    status = aggregated["status"]
    unstable = int(
        aggregated.get("unstable", pd.Series([False] * len(aggregated)))
        .fillna(False)
        .astype(bool)
        .sum()
    )
    values = [
        int((status == "PASS").sum()),
        int((status == "FAIL").sum()),
        int((status == "NOT_EVALUATED").sum()),
        int((status == "NOT_APPLICABLE").sum()),
        unstable,
    ]
    st.subheader("Run summary")
    for column, label, value in zip(
        st.columns(5),
        ["Passed", "Failed", "Not evaluated", "Not applicable", "Unstable"],
        values,
    ):
        column.metric(label, value)
    useful = [
        column
        for column in [
            "test_id",
            "metric",
            "judge_provider",
            "status",
            "final_score",
            "threshold",
            "mean",
            "median",
            "minimum",
            "maximum",
            "standard_deviation",
            "unstable",
            "successful_runs",
            "requested_runs",
            "error_count",
            "routed_models",
            "user_requests",
            "input_tokens",
            "output_tokens",
            "duration_ms",
            "premium_request_cost",
        ]
        if column in aggregated.columns
    ]
    st.dataframe(aggregated[useful], hide_index=True, width="stretch")
    with st.expander("Raw repetitions"):
        st.dataframe(raw, hide_index=True, width="stretch")


def _render_dashboard() -> None:
    st.subheader("Evaluation dashboard")
    results = st.session_state.get("results")
    raw = st.session_state.get("raw_results")
    if not isinstance(results, pd.DataFrame) or results.empty:
        st.info("Run an evaluation or open a previous run to view the dashboard.")
        return
    run_id = st.session_state.get("current_run_id")
    if run_id:
        st.caption(f"Run ID: {run_id}")

    total = len(results)
    passed = int((results["status"] == "PASS").sum())
    failed = int((results["status"] == "FAIL").sum())
    not_evaluated = int((results["status"] == "NOT_EVALUATED").sum())
    not_applicable = int((results["status"] == "NOT_APPLICABLE").sum())
    coverage = (passed + failed) / total * 100 if total else 0.0
    for column, label, value in zip(
        st.columns(5),
        ["Total results", "Passed", "Failed", "Not evaluated", "Coverage"],
        [total, passed, failed, not_evaluated, f"{coverage:.1f}%"],
    ):
        column.metric(label, value, help=f"Not applicable: {not_applicable}")

    scored = results[results["status"].isin(["PASS", "FAIL"])].copy()
    if "final_score" in scored:
        scored["final_score"] = pd.to_numeric(scored["final_score"], errors="coerce")
        scored = scored.dropna(subset=["final_score"])
    chart1, chart2 = st.columns(2)
    with chart1:
        st.subheader("Average score by metric")
        if not scored.empty:
            scores = scored.groupby("metric", as_index=False)["final_score"].mean()
            st.bar_chart(scores, x="metric", y="final_score")
        else:
            st.info("No evaluated scores available.")
    with chart2:
        st.subheader("Status distribution")
        distribution = (
            results["status"].value_counts().rename_axis("status").reset_index(name="count")
        )
        st.bar_chart(distribution, x="status", y="count")

    st.subheader("Test × metric matrix")
    if not scored.empty:
        matrix = scored.pivot_table(
            index="test_id", columns="metric", values="final_score", aggfunc="mean"
        )
        st.dataframe(matrix.style.format("{:.2f}"), width="stretch")
    _render_usage(results)
    st.subheader("Detailed results")
    status_table(results)
    with st.expander("Raw repetitions"):
        st.dataframe(raw if isinstance(raw, pd.DataFrame) else pd.DataFrame(), hide_index=True)


def _numeric_sum(dataframe: pd.DataFrame, column: str) -> float:
    if column not in dataframe:
        return 0.0
    return float(pd.to_numeric(dataframe[column], errors="coerce").fillna(0).sum())


def _distinct_csv_values(dataframe: pd.DataFrame, column: str) -> list[str]:
    if column not in dataframe:
        return []
    values: set[str] = set()
    for value in dataframe[column].dropna():
        values.update(item.strip() for item in str(value).split(",") if item.strip())
    return sorted(values)


def _render_usage(results: pd.DataFrame) -> None:
    st.subheader("Judge usage")
    tracked = {
        "judge_provider",
        "routed_models",
        "user_requests",
        "input_tokens",
        "output_tokens",
        "duration_ms",
        "premium_request_cost",
    }
    if not tracked.intersection(results.columns):
        st.caption("No judge usage metadata is available for this run.")
        return
    providers = _distinct_csv_values(results, "judge_provider")
    models = _distinct_csv_values(results, "routed_models")
    values = [
        _numeric_sum(results, "user_requests"),
        _numeric_sum(results, "input_tokens"),
        _numeric_sum(results, "output_tokens"),
        _numeric_sum(results, "duration_ms") / 1000,
    ]
    for column, label, value in zip(
        st.columns(4),
        ["Judge requests", "Input tokens", "Output tokens", "Duration (s)"],
        values,
    ):
        column.metric(label, f"{value:g}")
    c1, c2, c3 = st.columns(3)
    c1.metric("Premium request cost", f"{_numeric_sum(results, 'premium_request_cost'):g}")
    c2.metric("Providers", len(providers))
    c3.metric("Routed models", len(models))
    if providers:
        st.write("**Judges:** " + ", ".join(providers))
    if models:
        st.write("**Models:** " + ", ".join(models))


def _render_run_history() -> None:
    """Display unified history and preserve DeepEval resume."""

    st.subheader("Run History")

    runs = discover_runs()

    if not runs:
        st.info("No previous evaluation runs found.")
        return

    st.dataframe(
        pd.DataFrame(runs),
        hide_index=True,
        width="stretch",
    )

    run_ids = [
        str(run["run_id"])
        for run in runs
    ]

    selected_run = st.selectbox(
        "Previous run",
        options=run_ids,
        key="history_run_id",
    )

    # ---------------------------------------
    # LOAD UNIFIED HISTORY
    # ---------------------------------------

    try:
        history = load_unified_history(selected_run)
        unified = history["results"]

    except Exception as error:
        st.error("Unable to load unified history.")
        st.exception(error)
        return

    st.divider()
    st.subheader("Unified Run Summary")

    c1, c2, c3, c4 = st.columns(4)

    c1.metric(
        "Total Evaluations",
        history["total_results"],
    )

    c2.metric(
        "Passed",
        history["passed"],
    )

    c3.metric(
        "Failed",
        history["failed"],
    )

    c4.metric(
        "Incomplete",
        history["incomplete"],
    )

    # ---------------------------------------
    # DISPLAY RESULTS
    # ---------------------------------------

    if not unified.empty:

        st.subheader("Evaluation Results")

        display_columns = [
            column
            for column in [
                "scenario_id",
                "evaluation_mode",
                "evaluation_type",
                "metric",
                "engine",
                "score",
                "threshold",
                "status",
                "passed",
                "reason",
            ]
            if column in unified.columns
        ]

        st.dataframe(
            unified[display_columns],
            hide_index=True,
            width="stretch",
        )

        with st.expander("Evaluation Breakdown"):

            breakdown = (
                unified.groupby(
                    [
                        "evaluation_mode",
                        "evaluation_type",
                        "engine",
                    ],
                    dropna=False,
                )
                .size()
                .reset_index(name="count")
            )

            st.dataframe(
                breakdown,
                hide_index=True,
                width="stretch",
            )

    else:
        st.info(
            "No evaluation results are available "
            "for this run."
        )

    # ---------------------------------------
    # OPEN RUN
    # ---------------------------------------

    st.divider()
    st.subheader("Open Historical Run")

    if st.button(
        "Open Selected Run",
        width="stretch",
        key="open_unified_history_run",
    ):

        st.session_state["current_run_id"] = selected_run

        try:
            store = RunStore(selected_run)

            if store.has_results():
                open_run(selected_run)

            st.success(
                f"Selected run: {selected_run}"
            )

            st.rerun()

        except Exception as error:
            st.error("Unable to open the selected run.")
            st.exception(error)

    # ---------------------------------------
    # EXISTING DEEPEVAL RESUME
    # ---------------------------------------

    st.divider()
    st.subheader("Resume DeepEval Evaluation")

    st.caption(
        "Resume incomplete predefined DeepEval evaluations. "
        "Custom-only and multi-turn runs are not resumed "
        "through this workflow."
    )

    store = RunStore(selected_run)

    if not (
        store.has_dataset()
        and store.has_config()
    ):
        st.info(
            "This run does not contain the dataset and "
            "configuration required for DeepEval resume."
        )
        return

    retry_failed = st.checkbox(
        "Retry NOT_EVALUATED",
        value=True,
        key="retry_failed_history",
    )

    if not st.button(
        "Resume Selected DeepEval Run",
        type="primary",
        width="stretch",
        key="resume_selected_run",
    ):
        return

    try:
        dataset = store.load_dataset()
        config = store.load_config()

        metric_config = config.get(
            "metric_config_by_test",
            {},
        )

        metric_settings = config.get(
            "metric_settings",
            deepcopy(METRIC_CATALOG),
        )

        repetitions = int(
            config.get("repetitions", 1)
        )

        aggregation = config.get(
            "aggregation_method",
            "Mean",
        )

        instability = float(
            config.get("instability_threshold", 0.15)
        )

        provider = config.get(
            "judge_provider",
            DEFAULT_JUDGE_PROVIDER,
        )

        model = config.get("judge_model")

        configured_ids = {
            str(test_id)
            for test_id in metric_config
        }

        if configured_ids:

            dataset = dataset[
                dataset["id"]
                .astype(str)
                .isin(configured_ids)
            ].copy()

        elif "test_suite" in dataset.columns:

            quality = (
                dataset["test_suite"]
                .fillna("")
                .astype(str)
                .str.lower()
                .eq("quality")
            )

            dataset = dataset[quality].copy()

        if dataset.empty:
            st.error(
                "No quality cases are available to resume."
            )
            return

        if not metric_config:
            st.error(
                "This run has no saved DeepEval metric "
                "configuration and cannot be resumed."
            )
            return

        if provider in _generated_response_providers(dataset):

            st.error(
                f"Resume blocked: {provider} generated "
                "the responses being evaluated."
            )
            return

        progress = st.progress(0.0)
        progress_text = st.empty()

        def update_resume_progress(
            current,
            total,
            result,
        ):

            progress.progress(
                min(
                    current / total if total else 1.0,
                    1.0,
                )
            )

            progress_text.write(
                f"Resume {current}/{total}: "
                f"{result['test_id']} | "
                f"{result['metric']} | "
                f"Run {result['repetition']} | "
                f"{result['status']}"
            )

        with st.spinner(
            f"Resuming {provider} evaluation..."
        ):

            from evaluation.engine import run_evaluation
            run_id, raw, results = run_evaluation(
                dataframe=dataset,
                metric_config_by_test=metric_config,
                metric_settings=metric_settings,
                repetitions=repetitions,
                aggregation_method=aggregation,
                instability_threshold=instability,
                existing_run_id=selected_run,
                retry_not_evaluated=retry_failed,
                judge_provider=provider,
                judge_model=model,
                progress_callback=update_resume_progress,
            )

        progress.progress(1.0)

        st.session_state["current_run_id"] = run_id
        st.session_state["raw_results"] = raw
        st.session_state["results"] = results

        st.success(
            f"Run resumed successfully: {run_id}"
        )

    except Exception as error:
        st.error("Unable to resume the selected run.")
        st.exception(error)

def render_custom_metrics_page() -> None:
    """Dedicated navigation for existing metric builder and threshold configuration."""
    _initialize_state()
    st.caption("Create your own scoring criteria, then select them in AI Evaluation → Setup.")
    _render_metric_studio()


@st.dialog("Delete custom metric?")
def _confirm_metric_deletion(metric_id: str, metric_name: str) -> None:
    """Require a second explicit action before deleting a stored metric."""
    st.warning(f"Delete '{metric_name}'? This removes the saved custom metric.")
    left, right = st.columns(2)
    if left.button("Cancel", key="cancel_metric_delete", width="stretch"):
        st.rerun()
    if right.button("Delete permanently", type="primary", key="confirm_metric_delete", width="stretch"):
        try:
            CustomMetricStore().delete_metric(metric_id)
            st.rerun()
        except Exception as error:
            st.error(f"Unable to delete custom metric: {error}")
