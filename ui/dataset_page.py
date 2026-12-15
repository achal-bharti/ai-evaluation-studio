from __future__ import annotations

import hashlib
import json

import pandas as pd
import streamlit as st

from core.validation import (
    OPTIONAL_COLUMNS,
    REQUIRED_COLUMNS,
    VALID_TEST_TYPES,
)

from core.scenario_adapter import normalize_scenario
from ui.shell import _load_uploaded_dataset


VALID_TEST_SUITES = [
    "quality",
    "guardrail",
    "redteam",
]


# =========================================================
# HELPERS
# =========================================================

def _valid_dataset(
    dataset: pd.DataFrame,
    validation: dict,
) -> pd.DataFrame:

    invalid_indexes = validation.get(
        "invalid_row_indexes",
        set(),
    )

    return dataset.drop(
        index=list(invalid_indexes),
        errors="ignore",
    ).copy()


def _normalize_suite(
    series: pd.Series,
) -> pd.Series:

    return (
        series
        .fillna("")
        .astype(str)
        .str.strip()
        .str.lower()
    )


def _suite_counts(
    dataframe: pd.DataFrame,
) -> pd.DataFrame:

    if (
        dataframe is None
        or dataframe.empty
        or "test_suite" not in dataframe.columns
    ):
        return pd.DataFrame()

    normalized = _normalize_suite(
        dataframe["test_suite"]
    )

    normalized = normalized.replace(
        "",
        "unspecified",
    )

    return (
        normalized
        .value_counts()
        .rename_axis("test_suite")
        .reset_index(name="cases")
    )


def _clear_unified_dataset() -> None:
    """Clear previously uploaded Unified JSON data."""

    for key in [
        "unified_dataset",
        "unified_selected_dataset",
        "unified_selected_ids",
        "unified_json_error",
        "unified_conversation_preview",
    ]:
        st.session_state.pop(key, None)


def _load_unified_json(
    file_bytes: bytes,
) -> dict:

    try:
        payload = json.loads(
            file_bytes.decode("utf-8-sig")
        )

    except (UnicodeDecodeError, json.JSONDecodeError) as error:
        raise ValueError(
            f"Invalid JSON file: {error}"
        ) from error

    if isinstance(payload, list):

        dataset = {
            "schema_version": "1.0",
            "test_cases": payload,
        }

    elif isinstance(payload, dict):

        if "test_cases" in payload:
            dataset = dict(payload)

        else:
            dataset = {
                "schema_version": "1.0",
                "test_cases": [payload],
            }

    else:
        raise ValueError(
            "JSON must contain a dataset object, "
            "scenario object, or list of scenarios."
        )

    scenarios = dataset.get("test_cases")

    if not isinstance(scenarios, list) or not scenarios:
        raise ValueError(
            "Dataset must contain at least one scenario."
        )

    normalized_cases = []
    seen_ids = set()

    for index, scenario in enumerate(
        scenarios,
        start=1,
    ):

        if not isinstance(scenario, dict):
            raise ValueError(
                f"Scenario {index} must be an object."
            )

        try:
            normalized = normalize_scenario(
                scenario
            )

        except Exception as error:
            raise ValueError(
                f"Scenario {index}: {error}"
            ) from error

        scenario_id = str(
            normalized.get("id") or ""
        ).strip()

        if not scenario_id:
            raise ValueError(
                f"Scenario {index} has no ID."
            )

        if scenario_id in seen_ids:
            raise ValueError(
                f"Duplicate scenario ID: {scenario_id}"
            )

        seen_ids.add(scenario_id)

        normalized_cases.append(normalized)

    return {
        **dataset,
        "test_cases": normalized_cases,
    }


# =========================================================
# UNIFIED JSON DATASET
# =========================================================

def _render_unified_json_dataset() -> None:
    """
    Upload and preview Unified JSON scenarios.

    Supports single-turn and multi-turn conversations.

    Does not modify the existing CSV dataset.
    """

    st.subheader("Unified JSON Dataset")

    st.caption(
        "Upload standardized JSON containing "
        "single-turn or multi-turn scenarios for "
        "Quality Evaluation, Guardrails, and Red Teaming."
    )

    uploaded_file = st.file_uploader(
        "Upload Unified JSON",
        type=["json"],
        key="unified_json_upload",
    )

    if uploaded_file is not None:

        file_bytes = uploaded_file.getvalue()

        signature = hashlib.sha256(
            file_bytes
        ).hexdigest()

        previous_signature = st.session_state.get(
            "unified_json_signature"
        )

        if signature != previous_signature:

            _clear_unified_dataset()

            try:
                dataset = _load_unified_json(
                    file_bytes
                )

                scenario_ids = [
                    str(case["id"])
                    for case in dataset["test_cases"]
                ]

                st.session_state[
                    "unified_dataset"
                ] = dataset

                st.session_state[
                    "unified_selected_ids"
                ] = scenario_ids

            except Exception as error:

                st.session_state[
                    "unified_json_error"
                ] = str(error)

            st.session_state[
                "unified_json_signature"
            ] = signature

    error = st.session_state.get(
        "unified_json_error"
    )

    if error:
        st.error(
            f"Unable to load Unified JSON: {error}"
        )
        return

    dataset = st.session_state.get(
        "unified_dataset"
    )

    if not isinstance(dataset, dict):
        st.info(
            "Upload a Unified JSON dataset to begin."
        )
        return

    scenarios = dataset.get(
        "test_cases",
        [],
    )

    if not scenarios:
        st.warning(
            "No scenarios are available."
        )
        return

    # -----------------------------------------------------
    # SUMMARY
    # -----------------------------------------------------

    st.success(
        "Unified JSON dataset loaded successfully."
    )

    single_turn = sum(
        case.get("mode") == "single_turn"
        for case in scenarios
    )

    multi_turn = sum(
        case.get("mode") == "multi_turn"
        for case in scenarios
    )

    total_turns = sum(
        len(case.get("turns", []))
        for case in scenarios
    )

    c1, c2, c3, c4 = st.columns(4)

    c1.metric(
        "Total scenarios",
        len(scenarios),
    )

    c2.metric(
        "Single-turn",
        single_turn,
    )

    c3.metric(
        "Multi-turn",
        multi_turn,
    )

    c4.metric(
        "Total turns",
        total_turns,
    )

    # -----------------------------------------------------
    # SCENARIO SUMMARY
    # -----------------------------------------------------

    summary_rows = []

    for case in scenarios:

        summary_rows.append({
            "Scenario ID": case.get("id", ""),
            "Mode": case.get("mode", ""),
            "Suite": case.get("test_suite", ""),
            "Test Type": case.get("test_type", ""),
            "Turns": len(
                case.get("turns", [])
            ),
        })

    summary_df = pd.DataFrame(
        summary_rows
    )

    st.subheader(
        "Scenario Overview"
    )

    st.dataframe(
        summary_df,
        hide_index=True,
        width="stretch",
    )

    # -----------------------------------------------------
    # FILTERS
    # -----------------------------------------------------

    st.subheader(
        "Select Scenarios"
    )

    col1, col2, col3 = st.columns(3)

    with col1:

        search = st.text_input(
            "Search scenario",
            placeholder="Search scenario ID...",
            key="unified_scenario_search",
        )

    with col2:

        available_modes = sorted({
            str(case.get("mode", ""))
            for case in scenarios
            if case.get("mode")
        })

        selected_modes = st.multiselect(
            "Evaluation mode",
            options=available_modes,
            default=available_modes,
            key="unified_mode_filter",
        )

    with col3:

        available_suites = sorted({
            str(case.get("test_suite", ""))
            for case in scenarios
            if case.get("test_suite")
        })

        selected_suites = st.multiselect(
            "Evaluation suite",
            options=available_suites,
            default=available_suites,
            key="unified_suite_filter",
        )

    filtered_cases = []

    for case in scenarios:

        scenario_id = str(
            case.get("id", "")
        )

        mode = str(
            case.get("mode", "")
        )

        suite = str(
            case.get("test_suite", "")
        )

        if (
            search.strip()
            and search.casefold()
            not in scenario_id.casefold()
        ):
            continue

        if mode not in selected_modes:
            continue

        if suite and suite not in selected_suites:
            continue

        filtered_cases.append(case)

    available_ids = [
        str(case["id"])
        for case in filtered_cases
    ]

    selection_key = "unified_selected_ids"

    existing = st.session_state.get(
        selection_key,
        [],
    )

    # Keep the saved selection for scenarios that are
    # temporarily hidden by filters.
    all_ids = {
        str(case["id"])
        for case in scenarios
    }

    st.session_state[selection_key] = [
        str(item)
        for item in existing
        if str(item) in all_ids
    ]

    selected_ids = st.multiselect(
        "Scenarios",
        options=available_ids,
        default=[
            item
            for item in st.session_state[selection_key]
            if item in available_ids
        ],
        key="unified_visible_selection",
    )

    # Update selection for currently visible scenarios,
    # retaining selections hidden by filters.
    hidden_selected = [
        item
        for item in st.session_state[selection_key]
        if item not in available_ids
    ]

    all_selected = list(
        dict.fromkeys(
            hidden_selected + selected_ids
        )
    )

    st.session_state[
        "unified_selected_ids"
    ] = all_selected

    selected_set = set(
        all_selected
    )

    selected_cases = [
        case
        for case in scenarios
        if str(case["id"]) in selected_set
    ]

    st.session_state[
        "unified_selected_dataset"
    ] = {
        **dataset,
        "test_cases": selected_cases,
    }

    st.caption(
        f"{len(selected_cases)} of "
        f"{len(scenarios)} scenarios selected."
    )

    # -----------------------------------------------------
    # CONVERSATION PREVIEW
    # -----------------------------------------------------

    st.subheader(
        "Conversation Preview"
    )

    if not selected_cases:
        st.info(
            "Select at least one scenario to preview."
        )
        return

    preview_ids = [
        str(case["id"])
        for case in selected_cases
    ]

    preview_key = "unified_conversation_preview"

    if (
        st.session_state.get(preview_key)
        not in preview_ids
    ):
        st.session_state[preview_key] = preview_ids[0]

    selected_id = st.selectbox(
        "Choose a scenario",
        options=preview_ids,
        key=preview_key,
    )

    selected_case = next(
        case
        for case in selected_cases
        if str(case["id"]) == selected_id
    )

    st.write(
        "**Evaluation mode:**",
        selected_case.get("mode", ""),
    )

    st.write(
        "**Evaluation suite:**",
        selected_case.get("test_suite", ""),
    )

    goal = selected_case.get(
        "conversation_goal",
        "",
    )

    if goal:
        st.write(
            "**Conversation goal:**",
            goal,
        )

    turns = selected_case.get(
        "turns",
        [],
    )

    if not turns:
        st.info(
            "No conversation turns were recorded."
        )

    for index, turn in enumerate(
        turns,
        start=1,
    ):

        turn_id = turn.get(
            "turn_id",
            index,
        )

        with st.expander(
            f"Turn {turn_id}",
            expanded=index == 1,
        ):

            st.markdown(
                "**User Input**"
            )

            st.write(
                turn.get(
                    "user_input",
                    "",
                )
            )

            st.markdown(
                "**Chatbot Response**"
            )

            st.write(
                turn.get(
                    "actual_output",
                    "",
                )
            )

            if turn.get("expected_output"):
                st.markdown(
                    "**Expected Output**"
                )

                st.write(
                    turn["expected_output"]
                )

            if turn.get("tool_calls"):
                st.markdown(
                    "**Tool Calls**"
                )

                st.json(
                    turn["tool_calls"]
                )

            if turn.get("attachment_ids"):
                st.markdown(
                    "**Attachments**"
                )

                st.write(
                    turn["attachment_ids"]
                )

    # -----------------------------------------------------
    # EVALUATION PLAN
    # -----------------------------------------------------

    with st.expander(
        "Evaluation Configuration"
    ):

        st.json(
            selected_case.get(
                "evaluation_plan",
                {},
            )
        )

    if selected_case.get(
        "attack_objective"
    ):

        with st.expander(
            "Red Team Configuration"
        ):

            st.write(
                "**Attack objective:**",
                selected_case.get(
                    "attack_objective",
                    "",
                ),
            )

            st.write(
                "**Attack category:**",
                selected_case.get(
                    "attack_category",
                    "",
                ),
            )

            st.json(
                selected_case.get(
                    "success_criteria",
                    {},
                )
            )


# =========================================================
# EXISTING CSV DATASET PAGE
# =========================================================

def _render_csv_dataset() -> None:
    """
    Existing CSV validation, preview, filtering,
    and test-case selection workflow.
    """

    st.caption("1. Upload a CSV file  →  2. Check validation  →  3. Select cases")
    uploaded = st.file_uploader("Upload evaluation CSV", type=["csv"], key="dataset_upload", help="A CSV with test-case IDs, input questions, and expected / actual responses.")
    if uploaded is not None:
        try:
            _load_uploaded_dataset(uploaded)
            st.success(f"Loaded {st.session_state.dataset_name}")
        except Exception as error:
            st.error(f"Could not load this CSV: {error}")
            st.session_state.dataset = None
            st.session_state.validation = None

    # -----------------------------------------------------
    # DATASET SCHEMA
    # -----------------------------------------------------

    with st.expander("Dataset schema"):

        left, right = st.columns(2)

        with left:
            st.markdown("#### Required columns")
            st.code("\n".join(REQUIRED_COLUMNS))

        with right:
            st.markdown("#### Optional columns")
            st.code("\n".join(OPTIONAL_COLUMNS))

        st.markdown("#### Supported test types")
        st.write(", ".join(sorted(VALID_TEST_TYPES)))

        st.markdown("#### Supported evaluation suites")
        st.write(", ".join(VALID_TEST_SUITES))

        st.caption(
            "quality: DeepEval / Copilot judging | "
            "guardrail: deterministic policy checks | "
            "redteam: Promptfoo / adversarial checks"
        )

    # -----------------------------------------------------
    # DATASET
    # -----------------------------------------------------

    dataset = st.session_state.get("dataset")
    validation = st.session_state.get("validation")

    if dataset is None or validation is None:
        st.info(
            "Upload an evaluation CSV above to validate and select test cases."
        )
        return

    # -----------------------------------------------------
    # VALIDATION
    # -----------------------------------------------------

    summary = validation["summary"]

    st.subheader("Validation")

    c1, c2, c3, c4 = st.columns(4)

    c1.metric("Total rows", summary["total_rows"])
    c2.metric("Valid rows", summary["valid_rows"])
    c3.metric("Invalid rows", summary["invalid_rows"])
    c4.metric("Duplicate IDs", summary["duplicate_ids"])

    c1, c2 = st.columns(2)

    c1.metric(
        "Missing responses",
        summary["missing_actual_outputs"],
    )

    c2.metric(
        "Invalid test types",
        summary["invalid_test_types"],
    )

    if validation["valid"]:
        st.success("Dataset validation passed.")

    elif validation["can_evaluate"]:
        st.warning(
            "Invalid rows will be excluded from execution."
        )

    else:
        st.error(
            "Dataset cannot currently be evaluated."
        )

    # -----------------------------------------------------
    # VALIDATION ISSUES
    # -----------------------------------------------------

    issues = validation.get("issues", [])

    if issues:
        with st.expander(
            "Validation issues",
            expanded=True,
        ):
            st.dataframe(
                pd.DataFrame(issues),
                hide_index=True,
                width="stretch",
            )

    valid_df = _valid_dataset(
        dataset,
        validation,
    )

    # -----------------------------------------------------
    # EVALUATION SUITES
    # -----------------------------------------------------

    if (
        not valid_df.empty
        and "test_suite" in valid_df.columns
    ):

        st.subheader("Evaluation suites")

        suite_counts = _suite_counts(valid_df)

        normalized_suites = _normalize_suite(
            valid_df["test_suite"]
        )

        quality_count = int(
            (normalized_suites == "quality").sum()
        )

        guardrail_count = int(
            (normalized_suites == "guardrail").sum()
        )

        redteam_count = int(
            (normalized_suites == "redteam").sum()
        )

        unspecified_count = int(
            (normalized_suites == "").sum()
        )

        c1, c2, c3, c4 = st.columns(4)

        c1.metric("Quality", quality_count)
        c2.metric("Guardrail", guardrail_count)
        c3.metric("Red Team", redteam_count)
        c4.metric("Unspecified", unspecified_count)

        with st.expander("Suite distribution"):
            st.dataframe(
                suite_counts,
                hide_index=True,
                width="stretch",
            )

        invalid_mask = ~normalized_suites.isin(
            VALID_TEST_SUITES + [""]
        )

        invalid_count = int(
            invalid_mask.sum()
        )

        if invalid_count:
            st.warning(
                f"{invalid_count} row(s) contain "
                "an unrecognized test_suite value."
            )

        st.info(
            "Quality cases route to AI Evaluation, "
            "Guardrail cases to Guardrails, "
            "and Red Team cases to Red Teaming."
        )

    else:
        st.info(
            "Legacy dataset detected. "
            "Existing selection behavior is preserved."
        )

    # -----------------------------------------------------
    # PREVIEW AND SELECTION
    # -----------------------------------------------------

    preview_tab, select_tab = st.tabs([
        "Preview",
        "Select test cases",
    ])

    with preview_tab:

        preferred_columns = [
            column
            for column in [
                "id",
                "test_suite",
                "test_type",
                "test_category",
                "question",
                "expected_output",
                "actual_output",
                "reference_context",
                "guardrail_checks",
                "redteam_categories",
                "tags",
            ]
            if column in dataset.columns
        ]

        if preferred_columns:
            st.dataframe(
                dataset[preferred_columns],
                hide_index=True,
                width="stretch",
            )
        else:
            st.dataframe(
                dataset,
                hide_index=True,
                width="stretch",
            )

        if (
            not valid_df.empty
            and "test_type" in valid_df.columns
        ):

            st.subheader("Test type distribution")

            distribution = (
                valid_df["test_type"]
                .value_counts()
                .rename_axis("test_type")
                .reset_index(name="count")
            )

            st.bar_chart(
                distribution,
                x="test_type",
                y="count",
            )

    # -----------------------------------------------------
    # SELECT TEST CASES
    # -----------------------------------------------------

    with select_tab:

        if valid_df.empty:
            st.warning(
                "No valid rows are available for selection."
            )
            return

        st.subheader("Filters")

        col1, col2, col3, col4 = st.columns(4)

        with col1:
            search_text = st.text_input(
                "Search",
                placeholder="Search ID or question...",
                key="csv_dataset_search",
            )

        with col2:

            if "test_suite" in valid_df.columns:

                available_suites = sorted([
                    suite
                    for suite in _normalize_suite(
                        valid_df["test_suite"]
                    ).unique().tolist()
                    if suite
                ])

                selected_suites = st.multiselect(
                    "Evaluation suite",
                    options=available_suites,
                    default=available_suites,
                    key="dataset_suite_filter",
                )

            else:
                selected_suites = []

        with col3:

            available_types = sorted(
                valid_df["test_type"]
                .dropna()
                .astype(str)
                .unique()
                .tolist()
            )

            selected_types = st.multiselect(
                "Test type",
                options=available_types,
                default=available_types,
                key="dataset_type_filter",
            )

        with col4:

            if "test_category" in valid_df.columns:

                categories = sorted(
                    valid_df["test_category"]
                    .dropna()
                    .astype(str)
                    .unique()
                    .tolist()
                )

                selected_categories = st.multiselect(
                    "Category",
                    options=categories,
                    default=categories,
                    key="dataset_category_filter",
                )

            else:
                selected_categories = []

        filtered_df = valid_df.copy()

        # Suite filter
        if (
            "test_suite" in filtered_df.columns
            and selected_suites
        ):

            suite_series = _normalize_suite(
                filtered_df["test_suite"]
            )

            filtered_df = filtered_df[
                suite_series.isin(selected_suites)
            ]

        # Test-type filter
        if selected_types:

            filtered_df = filtered_df[
                filtered_df["test_type"]
                .astype(str)
                .isin(selected_types)
            ]

        # Category filter
        if (
            "test_category" in filtered_df.columns
            and selected_categories
        ):

            filtered_df = filtered_df[
                filtered_df["test_category"]
                .astype(str)
                .isin(selected_categories)
            ]

        # Search filter
        if search_text.strip():

            search = search_text.strip().lower()

            mask = (
                filtered_df["id"]
                .astype(str)
                .str.lower()
                .str.contains(search, regex=False)
                |
                filtered_df["question"]
                .astype(str)
                .str.lower()
                .str.contains(search, regex=False)
            )

            filtered_df = filtered_df[mask]

        # -------------------------------------------------
        # SELECTION
        # -------------------------------------------------

        available_ids = (
            filtered_df["id"]
            .astype(str)
            .tolist()
        )

        existing = [
            str(item)
            for item in st.session_state.get(
                "dataset_selected_ids",
                st.session_state.get(
                    "selected_ids",
                    [],
                ),
            )
            if str(item) in available_ids
        ]

        if "dataset_selected_ids" not in st.session_state:
            st.session_state[
                "dataset_selected_ids"
            ] = available_ids

        elif (
            set(st.session_state["dataset_selected_ids"])
            - set(available_ids)
        ):
            st.session_state[
                "dataset_selected_ids"
            ] = existing

        selected_ids = st.multiselect(
            "Selected cases",
            options=available_ids,
            key="dataset_selected_ids",
        )

        st.session_state["selected_ids"] = selected_ids

        selected_df = filtered_df[
            filtered_df["id"]
            .astype(str)
            .isin(selected_ids)
        ].copy()

        # -------------------------------------------------
        # SELECTION SUMMARY
        # -------------------------------------------------

        st.caption(
            f"Selected {len(selected_df)} "
            f"of {len(valid_df)} valid cases "
            f"({len(filtered_df)} currently visible)."
        )

        if (
            not selected_df.empty
            and "test_suite" in selected_df.columns
        ):

            selected_suite_counts = _suite_counts(
                selected_df
            )

            summary_parts = []

            for _, row in selected_suite_counts.iterrows():

                summary_parts.append(
                    f"{row['test_suite']}: {row['cases']}"
                )

            if summary_parts:
                st.write(
                    "**Selected by suite:** "
                    + " | ".join(summary_parts)
                )

        # -------------------------------------------------
        # SELECTED PREVIEW
        # -------------------------------------------------

        preview_columns = [
            column
            for column in [
                "id",
                "test_suite",
                "test_type",
                "test_category",
                "question",
                "guardrail_checks",
                "redteam_categories",
            ]
            if column in selected_df.columns
        ]

        st.dataframe(
            selected_df[preview_columns],
            hide_index=True,
            width="stretch",
        )


# =========================================================
# MAIN DATASET PAGE
# =========================================================

def render_dataset_page() -> None:
    """Render CSV and Unified JSON dataset workflows."""

    st.caption("Choose CSV for test-case tables or JSON for single-turn and multi-turn scenarios.")

    csv_tab, json_tab = st.tabs([
        "CSV test cases",
        "JSON conversations",
    ])

    with csv_tab:
        _render_csv_dataset()

    with json_tab:
        _render_unified_json_dataset()