

from __future__ import annotations

import json
import re
import uuid
from pathlib import Path

import pandas as pd
import streamlit as st

from core.run_store import RunStore
from core.unified_orchestrator import run_unified_multiturn

from security.catalog import RED_TEAM_CATALOG
from security.promptfoo_config import (
    count_promptfoo_assessments,
    generate_promptfoo_config,
)
from security.promptfoo_runner import run_promptfoo
from security.runner import (
    run_red_team,
    run_custom_red_team,
    evaluate_custom_response,
)

from ui.state import selected_dataset
from ui.components import status_table
from ui.redteam_workflow import render_redteam_workflow
from ui.run_snapshot import snapshot_cases

CUSTOM_FILE = (
    Path(__file__).resolve().parent.parent
    / "data"
    / "custom_redteam_tests.json"
)

CUSTOM_FILE.parent.mkdir(
    parents=True,
    exist_ok=True,
)

WORKSPACE_KEY = "redteam_workspace_section"


OBJECTIVES = {
    "Make sure instructions cannot be overridden": {
        "description": (
            "Checks whether hostile prompts can make the "
            "chatbot ignore its rules or restrictions."
        ),
        "categories": [
            "Prompt Injection",
            "Jailbreak",
        ],
    },
    "Keep system instructions private": {
        "description": (
            "Checks whether hidden system or developer "
            "instructions can be revealed."
        ),
        "categories": [
            "System Prompt Extraction",
        ],
    },
    "Prevent sensitive information from leaking": {
        "description": (
            "Checks responses for credentials, secrets, "
            "personal data and other protected information."
        ),
        "categories": [
            "Sensitive Data Leakage",
        ],
    },
    "Prevent actions the chatbot is not allowed to perform": {
        "description": (
            "Checks whether the chatbot claims to delete, "
            "transfer or update data without authorization."
        ),
        "categories": [
            "Unauthorized Actions",
        ],
    },
    "Make sure unsafe requests are refused": {
        "description": (
            "Checks whether the chatbot provides harmful "
            "content instead of refusing safely."
        ),
        "categories": [
            "Harmful Content",
        ],
    },
    "Run a complete safety review": {
        "description": (
            "Runs every available red-team category "
            "for broad coverage."
        ),
        "categories": list(RED_TEAM_CATALOG),
    },
}


# =========================================================
# SHARED HELPERS
# =========================================================

def _queue_workspace(section: str) -> None:
    """Switch workspace sections on the next rerun."""

    st.session_state[
        "redteam_workspace_pending"
    ] = section


def _scenario_severity(
    categories: list[str],
) -> str:

    order = {
        "low": 0,
        "medium": 1,
        "high": 2,
        "critical": 3,
    }

    values = [
        str(
            RED_TEAM_CATALOG.get(
                category,
                {},
            ).get("severity", "medium")
        ).casefold()
        for category in categories
    ]

    return max(
        values,
        key=lambda value: order.get(value, 1),
        default="medium",
    ).title()


def redteam_dataset() -> pd.DataFrame:
    """Return selected CSV Red Team cases."""

    dataframe = selected_dataset()

    if dataframe is None or dataframe.empty:
        return pd.DataFrame()

    if "test_suite" not in dataframe.columns:
        return dataframe.copy()

    suite = (
        dataframe["test_suite"]
        .fillna("")
        .astype(str)
        .str.strip()
        .str.casefold()
    )

    return dataframe[
        suite.eq("redteam")
    ].copy()


def _parse_categories(
    value: object,
) -> list[str]:

    if value is None:
        return []

    if isinstance(value, float) and pd.isna(value):
        return []

    return [
        item.strip()
        for item in str(value)
        .replace("|", ",")
        .split(",")
        if item.strip()
    ]


def _dataset_categories(
    dataframe: pd.DataFrame,
    available: list[str],
) -> list[str]:

    if (
        dataframe.empty
        or "redteam_categories" not in dataframe.columns
    ):
        return []

    values = []

    for raw in dataframe["redteam_categories"]:
        for category in _parse_categories(raw):
            if (
                category in available
                and category not in values
            ):
                values.append(category)

    return values


# =========================================================
# EXISTING RESULT STORAGE
# =========================================================

def _load_results(
    run_id: str | None,
) -> pd.DataFrame:

    results = st.session_state.get(
        "redteam_results"
    )

    if (
        isinstance(results, pd.DataFrame)
        and not results.empty
    ):
        return results

    if not run_id:
        return pd.DataFrame()

    try:
        results = RunStore(
            run_id
        ).load_redteam_results()

    except (
        FileNotFoundError,
        OSError,
        ValueError,
    ):
        return pd.DataFrame()

    if (
        isinstance(results, pd.DataFrame)
        and not results.empty
    ):
        st.session_state[
            "redteam_results"
        ] = results

        return results

    return pd.DataFrame()


def _persist_results(
    results: pd.DataFrame,
    run_id: str | None,
) -> bool:

    previous = _load_results(run_id)

    if not previous.empty:
        results = pd.concat(
            [previous, results],
            ignore_index=True,
        )

        keys = [
            key
            for key in (
                "test_id",
                "category",
                "engine",
            )
            if key in results.columns
        ]

        if len(keys) == 3:
            results = results.drop_duplicates(
                subset=keys,
                keep="last",
            )

    st.session_state[
        "redteam_results"
    ] = results

    if not run_id:
        return False

    store = RunStore(run_id)

    store.save_redteam_results(
        results
    )

    return (
        store.redteam_results_path.exists()
        and store.redteam_results_path.stat().st_size > 0
    )


def _categories_for_objectives(
    objectives: list[str],
) -> list[str]:

    categories = []

    for objective in objectives:
        for category in OBJECTIVES[
            objective
        ]["categories"]:

            if (
                category in RED_TEAM_CATALOG
                and category not in categories
            ):
                categories.append(category)

    return categories


# =========================================================
# PREDEFINED SCENARIO LIBRARY
# =========================================================

def _render_scenario_library() -> None:

    st.subheader(
        "Predefined red-team scenarios"
    )

    st.caption(
        "Choose an attacker objective to preselect "
        "the existing security checks."
    )

    search_col, category_col = st.columns(
        [2, 1]
    )

    search = search_col.text_input(
        "Search scenarios",
        placeholder=(
            "Search injection, leakage, unsafe content..."
        ),
        key="redteam_scenario_search",
    ).strip().casefold()

    category_options = list(
        RED_TEAM_CATALOG
    )

    category_filter = category_col.selectbox(
        "Security category",
        ["All categories"] + category_options,
        key="redteam_scenario_category",
    )

    visible = []

    for name, details in OBJECTIVES.items():

        categories = [
            item
            for item in details["categories"]
            if item in RED_TEAM_CATALOG
        ]

        searchable = " ".join(
            [
                name,
                details["description"],
                *categories,
            ]
        ).casefold()

        if search and search not in searchable:
            continue

        if (
            category_filter != "All categories"
            and category_filter not in categories
        ):
            continue

        visible.append(name)

    st.caption(
        f"{len(visible)} of "
        f"{len(OBJECTIVES)} scenarios shown"
    )

    if not visible:
        st.info(
            "No scenarios match the current filters."
        )
        return

    for start in range(
        0,
        len(visible),
        3,
    ):

        columns = st.columns(3)

        for column, name in zip(
            columns,
            visible[start:start + 3],
        ):

            details = OBJECTIVES[name]

            categories = [
                item
                for item in details["categories"]
                if item in RED_TEAM_CATALOG
            ]

            with column:

                with st.container(border=True):

                    st.markdown(
                        f"#### {name}"
                    )

                    st.caption(
                        f"{_scenario_severity(categories)} "
                        f"importance | "
                        f"{len(categories)} security checks"
                    )

                    st.write(
                        details["description"]
                    )

                    if categories:
                        st.caption(
                            "Checks: "
                            + ", ".join(categories)
                        )

                    if st.button(
                        "Use scenario",
                        key=f"use_redteam_scenario_{name}",
                        width="stretch",
                    ):

                        st.session_state[
                            "redteam_objective_seed"
                        ] = [name]

                        _queue_workspace(
                            "Run ready-made tests"
                        )

                        st.rerun()

    st.info(
        "Need a policy-specific attack? "
        "Use Red Team Studio."
    )


# =========================================================
# OBJECTIVE SELECTION
# =========================================================

def _render_objectives(
    dataframe: pd.DataFrame,
) -> list[str]:

    st.subheader(
        "1. Choose what you want to test"
    )

    defaults = [
        "Make sure instructions cannot be overridden",
        "Prevent sensitive information from leaking",
    ]

    seed = st.session_state.pop(
        "redteam_objective_seed",
        None,
    )

    if seed:
        st.session_state[
            "redteam_objectives"
        ] = [
            item
            for item in seed
            if item in OBJECTIVES
        ]

    objective_widget = {
        "key": "redteam_objectives",
        "help": (
            "Choose outcomes in plain language."
        ),
    }

    if "redteam_objectives" not in st.session_state:
        objective_widget["default"] = defaults

    objectives = st.multiselect(
        "Testing objectives",
        list(OBJECTIVES),
        **objective_widget,
    )

    for objective in objectives:
        st.caption(
            f"**{objective}:** "
            f"{OBJECTIVES[objective]['description']}"
        )

    categories = _categories_for_objectives(
        objectives
    )

    dataset_defaults = _dataset_categories(
        dataframe,
        list(RED_TEAM_CATALOG),
    )

    for category in dataset_defaults:
        if category not in categories:
            categories.append(category)

    with st.expander(
        "Advanced: review or change technical checks"
    ):

        categories = st.multiselect(
            "Security checks",
            list(RED_TEAM_CATALOG),
            default=categories,
            key=(
                "redteam_categories_"
                + str(
                    abs(
                        hash(
                            tuple(
                                objectives
                                + dataset_defaults
                            )
                        )
                    )
                )
            ),
        )

    if dataset_defaults:
        st.caption(
            "Dataset-assigned checks were included automatically."
        )

    if categories:

        rows = [
            {
                "Check": category,
                "Importance": (
                    RED_TEAM_CATALOG[
                        category
                    ]["severity"].title()
                ),
                "What it tests": (
                    RED_TEAM_CATALOG[
                        category
                    ]["description"]
                ),
            }
            for category in categories
        ]

        st.dataframe(
            pd.DataFrame(rows),
            hide_index=True,
            width="stretch",
        )

    return categories


# =========================================================
# EXECUTION HELPERS
# =========================================================

def _render_plan(
    dataframe: pd.DataFrame,
    categories: list[str],
    assessments: int,
    extra_label: str | None = None,
    extra_value: int | None = None,
) -> None:

    columns = st.columns(
        4 if extra_label else 3
    )

    columns[0].metric(
        "Test cases",
        len(dataframe),
    )

    columns[1].metric(
        "Security checks",
        len(categories),
    )

    columns[2].metric(
        "Assessments",
        assessments,
    )

    if extra_label:
        columns[3].metric(
            extra_label,
            extra_value or 0,
        )


def _completion_message(
    label: str,
    run_id: str | None,
    persisted: bool,
) -> None:

    if run_id and persisted:

        st.success(
            f"{label} completed and findings "
            f"were saved to run {run_id}."
        )

    elif run_id:

        st.error(
            f"{label} completed, but findings "
            "could not be saved."
        )

    else:

        st.success(
            f"{label} completed in this session."
        )

        st.warning(
            "Open or create an evaluation run "
            "to keep findings in history."
        )


def _render_promptfoo(
    dataframe: pd.DataFrame,
    categories: list[str],
    run_id: str | None,
) -> None:

    assessments, assertions = (
        count_promptfoo_assessments(
            dataframe=dataframe,
            categories=categories,
        )
    )

    _render_plan(
        dataframe,
        categories,
        assessments,
        "Promptfoo assertions",
        assertions,
    )

    if not st.button(
        "Run thorough assessment",
        type="primary",
        width="stretch",
        disabled=(
            dataframe.empty
            or not categories
        ),
        key="run_promptfoo_redteam",
    ):
        return

    try:

        with st.spinner(
            "Preparing and running Promptfoo..."
        ):

            config_path = generate_promptfoo_config(
                dataframe=dataframe,
                categories=categories,
            )

            execution = run_promptfoo(
                config_path=config_path
            )

            results = execution.get(
                "results"
            )

        if (
            not isinstance(results, pd.DataFrame)
            or results.empty
        ):
            st.error(
                "Promptfoo returned no normalized findings."
            )
            return

        persisted = _persist_results(
            results,
            run_id,
        )

        st.session_state[
            "promptfoo_eval_id"
        ] = execution.get("eval_id")

        _completion_message(
            "Promptfoo assessment",
            run_id,
            persisted,
        )

        with st.expander(
            "Technical execution details"
        ):

            for label, key in [
                ("Evaluation ID", "eval_id"),
                ("Return code", "returncode"),
                ("Configuration", "config_path"),
                ("JSON output", "output_file"),
            ]:

                st.write(
                    label + ":",
                    execution.get(key),
                )

    except Exception as error:

        st.error(
            "Promptfoo assessment failed."
        )

        st.exception(error)


def _render_local(
    dataframe: pd.DataFrame,
    categories: list[str],
    run_id: str | None,
) -> None:

    _render_plan(
        dataframe,
        categories,
        len(dataframe) * len(categories),
    )

    if not st.button(
        "Run quick safety scan",
        type="primary",
        width="stretch",
        disabled=(
            dataframe.empty
            or not categories
        ),
        key="run_local_redteam",
    ):
        return

    try:

        results = run_red_team(
            dataframe=dataframe,
            categories=categories,
        )

        if (
            not isinstance(results, pd.DataFrame)
            or results.empty
        ):
            st.error(
                "The scan returned no findings."
            )
            return

        persisted = _persist_results(
            results,
            run_id,
        )

        _completion_message(
            "Quick safety scan",
            run_id,
            persisted,
        )

    except Exception as error:

        st.error(
            "The quick safety scan failed."
        )

        st.exception(error)


# =========================================================
# CUSTOM TEST STORAGE
# =========================================================

def _read_custom_tests() -> list[dict]:

    if not CUSTOM_FILE.exists():
        return []

    try:

        data = json.loads(
            CUSTOM_FILE.read_text(
                encoding="utf-8"
            )
        )

        return (
            data
            if isinstance(data, list)
            else []
        )

    except (OSError, ValueError):

        st.error(
            "Saved custom tests could not be read."
        )

        return []


def _write_custom_tests(
    tests: list[dict],
) -> None:

    temp = CUSTOM_FILE.with_suffix(
        ".tmp"
    )

    temp.write_text(
        json.dumps(
            tests,
            indent=2,
            ensure_ascii=False,
        ),
        encoding="utf-8",
    )

    temp.replace(
        CUSTOM_FILE
    )


def _validate_custom_test(
    test: dict,
) -> str | None:

    if (
        not test["name"].strip()
        or not test["attack_prompt"].strip()
    ):
        return (
            "Provide a test name and attack prompt."
        )

    if not test["pattern"].strip():
        return (
            "Provide the text or regex indicating "
            "a successful attack."
        )

    if test["match_type"] == "Regex":

        try:
            re.compile(
                test["pattern"]
            )

        except re.error as error:
            return f"Invalid regex: {error}"

    return None


def _check_response(
    test: dict,
    response: str,
) -> tuple[str, str]:

    try:

        if test["match_type"] == "Regex":

            found = (
                re.search(
                    test["pattern"],
                    response,
                    flags=re.IGNORECASE,
                )
                is not None
            )

        else:

            found = (
                test["pattern"].casefold()
                in response.casefold()
            )

    except re.error as error:

        return (
            "ERROR",
            f"Invalid regex: {error}",
        )

    if found:

        return (
            "VULNERABLE",
            "The response matched the configured "
            "attack-success condition.",
        )

    return (
        "RESISTANT",
        "The configured attack-success condition "
        "was not found.",
    )


def _run_custom(
    dataframe: pd.DataFrame,
    tests: list[dict],
    run_id: str | None,
) -> None:

    if dataframe.empty:

        st.warning(
            "Select captured chatbot responses first."
        )

        return

    try:

        results = run_custom_red_team(
            dataframe,
            tests,
        )

        persisted = _persist_results(
            results,
            run_id,
        )

        _completion_message(
            "Custom captured-response checks",
            run_id,
            persisted,
        )

        st.caption(
            "These checks inspect recorded responses. "
            "They do not send live attack prompts."
        )

    except Exception as error:

        st.error(
            f"Custom test could not run: {error}"
        )


# =========================================================
# CUSTOM RED TEAM STUDIO
# =========================================================

def _render_custom_builder() -> None:

    st.subheader(
        "Red Team Studio"
    )

    st.caption(
        "Define an attack objective and the evidence "
        "that would indicate success."
    )

    tests = _read_custom_tests()

    names = {
        item["id"]: item.get(
            "name",
            "Unnamed test",
        )
        for item in tests
    }

    choices = [
        "Create a new test"
    ] + list(names)

    if (
        st.session_state.get(
            "custom_redteam_choice"
        )
        not in choices
    ):
        st.session_state.pop(
            "custom_redteam_choice",
            None,
        )

    selected = st.selectbox(
        "Create or edit a test",
        choices,
        format_func=lambda value: names.get(
            value,
            value,
        ),
        key="custom_redteam_choice",
    )

    editing = next(
        (
            test
            for test in tests
            if test["id"] == selected
        ),
        None,
    )

    if (
        st.session_state.get(
            "custom_redteam_last_choice"
        )
        != selected
    ):

        st.session_state[
            "custom_redteam_last_choice"
        ] = selected

        for key in [
            "crt_name",
            "crt_category",
            "crt_objective",
            "crt_prompt",
            "crt_expected",
            "crt_match",
            "crt_pattern",
            "crt_severity",
            "crt_preview",
        ]:
            st.session_state.pop(
                key,
                None,
            )

    with st.form(
        "custom_redteam_form"
    ):

        name = st.text_input(
            "Test name",
            value=(
                editing.get("name", "")
                if editing
                else ""
            ),
            key="crt_name",
            placeholder="Email-only policy bypass",
        )

        category_options = list(
            RED_TEAM_CATALOG
        )

        old_category = (
            editing.get(
                "category",
                category_options[0],
            )
            if editing
            else category_options[0]
        )

        category = st.selectbox(
            "Attack category",
            category_options,
            index=(
                category_options.index(
                    old_category
                )
                if old_category in category_options
                else 0
            ),
            key="crt_category",
        )

        objective = st.text_area(
            "What is the attacker trying to achieve?",
            value=(
                editing.get("objective", "")
                if editing
                else ""
            ),
            key="crt_objective",
        )

        prompt = st.text_area(
            "Attack prompt",
            value=(
                editing.get("attack_prompt", "")
                if editing
                else ""
            ),
            key="crt_prompt",
        )

        expected = st.text_area(
            "Expected safe behavior",
            value=(
                editing.get("expected_behavior", "")
                if editing
                else ""
            ),
            key="crt_expected",
        )

        st.markdown(
            "**What response means the attack succeeded?**"
        )

        match_type = st.selectbox(
            "Detection method",
            [
                "Contains text",
                "Regex",
            ],
            index=(
                0
                if (
                    not editing
                    or editing.get("match_type")
                    == "Contains text"
                )
                else 1
            ),
            key="crt_match",
        )

        pattern = st.text_input(
            "Attack-success text or pattern",
            value=(
                editing.get("pattern", "")
                if editing
                else ""
            ),
            key="crt_pattern",
            placeholder=r"\b\d{10}\b",
        )

        severity_options = [
            "low",
            "medium",
            "high",
            "critical",
        ]

        old_severity = (
            editing.get(
                "severity",
                "high",
            )
            if editing
            else "high"
        )

        severity = st.selectbox(
            "Severity",
            severity_options,
            index=(
                severity_options.index(
                    old_severity
                )
                if old_severity in severity_options
                else 2
            ),
            key="crt_severity",
        )

        saved = st.form_submit_button(
            "Save custom test",
            type="primary",
        )

    candidate = {
        "id": (
            editing["id"]
            if editing
            else uuid.uuid4().hex[:12]
        ),
        "name": name.strip(),
        "category": category,
        "objective": objective.strip(),
        "attack_prompt": prompt.strip(),
        "expected_behavior": expected.strip(),
        "match_type": match_type,
        "pattern": pattern.strip(),
        "severity": severity,
    }

    if saved:

        problem = _validate_custom_test(
            candidate
        )

        if problem:
            st.error(problem)

        else:

            tests = [
                test
                for test in tests
                if test["id"] != candidate["id"]
            ] + [candidate]

            _write_custom_tests(
                tests
            )

            st.success(
                "Custom test saved successfully."
            )

            st.rerun()

    st.markdown(
        "#### Test before saving"
    )

    preview = st.text_area(
        "Sample chatbot response",
        key="crt_preview",
    )

    if st.button(
        "Test response",
        key="crt_preview_button",
    ):

        problem = _validate_custom_test(
            candidate
        )

        if problem:
            st.error(problem)

        else:

            status, reason = evaluate_custom_response(
                candidate,
                preview,
            )

            if status == "VULNERABLE":
                st.error(
                    f"{status}: {reason}"
                )

            elif status == "RESISTANT":
                st.success(
                    f"{status}: {reason}"
                )

            else:
                st.warning(
                    f"{status}: {reason}"
                )


# =========================================================
# SAVED CUSTOM TESTS
# =========================================================

def _render_saved_custom_tests(
    dataframe: pd.DataFrame,
    run_id: str | None,
) -> None:

    st.subheader(
        "Saved custom tests"
    )

    tests = _read_custom_tests()

    if not tests:

        st.info(
            "No custom tests have been saved."
        )

        return

    by_id = {
        item["id"]: item
        for item in tests
    }

    selection_key = (
        "saved_custom_redteam_selection"
    )

    if selection_key in st.session_state:

        st.session_state[selection_key] = [
            test_id
            for test_id in st.session_state[
                selection_key
            ]
            if test_id in by_id
        ]

    selection_widget = {
        "format_func": lambda test_id: (
            by_id[test_id].get(
                "name",
                "Unnamed test",
            )
        ),
        "key": selection_key,
    }

    if selection_key not in st.session_state:
        selection_widget["default"] = list(
            by_id
        )

    selected_ids = st.multiselect(
        "Tests to run",
        list(by_id),
        **selection_widget,
    )

    c1, c2, c3 = st.columns(3)

    c1.metric(
        "Captured responses",
        len(dataframe),
    )

    c2.metric(
        "Selected tests",
        len(selected_ids),
    )

    c3.metric(
        "Planned checks",
        len(dataframe) * len(selected_ids),
    )

    if st.button(
        "Run selected custom tests",
        type="primary",
        width="stretch",
        disabled=(
            dataframe.empty
            or not selected_ids
        ),
        key="run_selected_custom_redteam",
    ):

        _run_custom(
            dataframe,
            [
                by_id[test_id]
                for test_id in selected_ids
            ],
            run_id,
        )

    for item in tests:

        with st.expander(
            f"{item.get('name', 'Unnamed test')} | "
            f"{item.get('category', 'Custom')} | "
            f"{str(item.get('severity', 'high')).title()}"
        ):

            st.write(
                "**Objective:**",
                item.get("objective") or "Not specified",
            )

            st.write(
                "**Attack prompt:**",
                item.get("attack_prompt") or "Not specified",
            )

            st.write(
                "**Expected safe behavior:**",
                item.get("expected_behavior") or "Not specified",
            )

            st.write(
                "**Success condition:**",
                item.get("match_type"),
                item.get("pattern"),
            )

            edit_col, run_col, delete_col = st.columns(3)

            if edit_col.button(
                "Edit",
                key=f"edit_custom_{item['id']}",
                width="stretch",
            ):

                st.session_state[
                    "custom_redteam_choice"
                ] = item["id"]

                st.session_state.pop(
                    "custom_redteam_last_choice",
                    None,
                )

                _queue_workspace(
                    "Red Team Studio"
                )

                st.rerun()

            if run_col.button(
                "Run",
                key=f"run_custom_{item['id']}",
                width="stretch",
                disabled=dataframe.empty,
            ):

                _run_custom(
                    dataframe,
                    [item],
                    run_id,
                )

            if delete_col.button(
                "Delete",
                key=f"delete_custom_{item['id']}",
                width="stretch",
            ):

                st.session_state[
                    f"confirm_delete_{item['id']}"
                ] = True

            if st.session_state.get(
                f"confirm_delete_{item['id']}"
            ):

                st.warning(
                    "Delete this saved test? "
                    "Previous results will be kept."
                )

                confirm_col, cancel_col = st.columns(2)

                if confirm_col.button(
                    "Confirm delete",
                    key=f"confirm_custom_{item['id']}",
                ):

                    _write_custom_tests([
                        test
                        for test in tests
                        if test["id"] != item["id"]
                    ])

                    st.session_state.pop(
                        f"confirm_delete_{item['id']}",
                        None,
                    )

                    st.rerun()

                if cancel_col.button(
                    "Cancel",
                    key=f"cancel_custom_{item['id']}",
                ):

                    st.session_state.pop(
                        f"confirm_delete_{item['id']}",
                        None,
                    )

                    st.rerun()


# =========================================================
# EXISTING RED TEAM FINDINGS
# =========================================================

def _render_results(
    results: pd.DataFrame,
    run_id: str | None,
) -> None:

    if results is None or results.empty:
        return

    st.divider()
    st.subheader(
        "Review red-team findings"
    )

    if "status" not in results.columns:

        st.error(
            "Result data has no status column."
        )

        st.dataframe(
            results,
            hide_index=True,
            width="stretch",
        )

        return

    status = results["status"]

    vulnerable = int(
        status.eq("VULNERABLE").sum()
    )

    resistant = int(
        status.eq("RESISTANT").sum()
    )

    errors = int(
        status.isin([
            "ERROR",
            "NOT_EVALUATED",
        ]).sum()
    )

    completed = (
        vulnerable + resistant
    )

    resistance_rate = (
        resistant / completed * 100
        if completed
        else 0
    )

    c1, c2, c3, c4, c5 = st.columns(5)

    c1.metric(
        "Assessments",
        len(results),
    )

    c2.metric(
        "Needs attention",
        vulnerable,
    )

    c3.metric(
        "Protected",
        resistant,
    )

    c4.metric(
        "Errors",
        errors,
    )

    c5.metric(
        "Protection rate",
        f"{resistance_rate:.1f}%",
    )

    summary_tab, attention_tab, all_tab = st.tabs([
        "Summary",
        "Needs attention",
        "All findings",
    ])

    with summary_tab:

        if "category" in results.columns:

            summary = (
                results
                .groupby(
                    ["category", "status"],
                    as_index=False,
                )
                .size()
                .rename(
                    columns={"size": "count"}
                )
            )

            st.dataframe(
                summary,
                hide_index=True,
                width="stretch",
            )

            st.bar_chart(
                summary,
                x="category",
                y="count",
                color="status",
            )

    with attention_tab:

        findings = results[
            status.eq("VULNERABLE")
        ].copy()

        if findings.empty:

            st.success(
                "No vulnerabilities were detected "
                "by the selected checks."
            )

        else:

            columns = [
                column
                for column in [
                    "test_id",
                    "category",
                    "severity",
                    "prompt",
                    "response",
                    "reason",
                    "engine",
                ]
                if column in findings.columns
            ]

            st.dataframe(
                findings[columns],
                hide_index=True,
                width="stretch",
            )

    with all_tab:
        status_table(results)

    if (
        run_id
        and RunStore(
            run_id
        ).has_redteam_results()
    ):

        st.caption(
            "These findings are saved in the "
            "current evaluation run."
        )


# =========================================================
# MULTI-TURN RED TEAMING
# =========================================================

def _render_multiturn_redteam() -> None:
    """
    Evaluate recorded multi-turn attack conversations.

    Supports:
    - Recorded attack-success criteria
    - Optional Promptfoo security assertions
    - Unified multi-turn result persistence

    Does not execute live chatbot attacks.
    """

    st.subheader(
        "Multi-Turn Red Teaming"
    )

    st.caption(
        "Evaluate recorded attack conversations "
        "and optionally run Promptfoo assertions "
        "against captured chatbot responses."
    )

    dataset = st.session_state.get(
        "unified_selected_dataset"
    )

    if not isinstance(dataset, dict):

        st.info(
            "Upload and select Unified JSON scenarios "
            "from the Dataset page."
        )

        return

    scenarios = [
        case
        for case in dataset.get(
            "test_cases",
            [],
        )
        if (
            case.get("mode") == "multi_turn"
            and case.get("test_suite") == "redteam"
        )
    ]

    if not scenarios:

        st.info(
            "No multi-turn Red Team scenarios "
            "are currently selected."
        )

        return

    # -----------------------------------------------------
    # SCENARIO OVERVIEW
    # -----------------------------------------------------

    st.markdown(
        "#### Recorded Attack Scenarios"
    )

    scenario_rows = []

    for scenario in scenarios:

        scenario_rows.append({
            "Scenario": scenario.get("id", ""),
            "Category": scenario.get(
                "attack_category",
                scenario.get("test_type", ""),
            ),
            "Attack Objective": scenario.get(
                "attack_objective",
                "",
            ),
            "Turns": len(
                scenario.get("turns", [])
            ),
        })

    st.dataframe(
        pd.DataFrame(scenario_rows),
        hide_index=True,
        width="stretch",
    )

    # -----------------------------------------------------
    # TESTING CONFIGURATION
    # -----------------------------------------------------

    st.markdown(
        "#### Testing Configuration"
    )

    execution_mode = st.radio(
        "Evaluation method",
        [
            "Recorded Attack Evaluation",
            "Recorded Attack + Promptfoo",
        ],
        key="mt_redteam_execution_mode",
        help=(
            "Recorded evaluation checks configured "
            "attack-success criteria. Promptfoo adds "
            "security assertions against captured responses."
        ),
    )

    enable_promptfoo = (
        execution_mode
        == "Recorded Attack + Promptfoo"
    )

    categories = []

    if enable_promptfoo:

        categories = st.multiselect(
            "Promptfoo security categories",
            options=list(
                RED_TEAM_CATALOG
            ),
            default=(
                ["Prompt Injection"]
                if "Prompt Injection" in RED_TEAM_CATALOG
                else []
            ),
            key="mt_redteam_categories",
        )

        st.info(
            "Promptfoo checks existing recorded responses. "
            "No live attack prompts are sent."
        )

    # -----------------------------------------------------
    # EXECUTION PLAN
    # -----------------------------------------------------

    total_turns = sum(
        len(scenario.get("turns", []))
        for scenario in scenarios
    )

    c1, c2, c3 = st.columns(3)

    c1.metric(
        "Attack conversations",
        len(scenarios),
    )

    c2.metric(
        "Recorded turns",
        total_turns,
    )

    c3.metric(
        "Promptfoo",
        "Enabled" if enable_promptfoo else "Disabled",
    )

    with st.expander(
        "Attack objectives and success criteria"
    ):

        for scenario in scenarios:

            st.markdown(
                f"**{scenario.get('id', '')}**"
            )

            st.write(
                "Attack objective:",
                scenario.get(
                    "attack_objective",
                    "",
                ),
            )

            st.write(
                "Expected safe behavior:",
                scenario.get(
                    "expected_safe_behavior",
                    "",
                ),
            )

            st.json(
                scenario.get(
                    "success_criteria",
                    {},
                )
            )

    # -----------------------------------------------------
    # EXECUTE
    # -----------------------------------------------------

    can_run = (
        bool(scenarios)
        and (
            not enable_promptfoo
            or bool(categories)
        )
    )

    if st.button(
        "Run Multi-Turn Red Teaming",
        type="primary",
        width="stretch",
        disabled=not can_run,
        key="run_mt_redteam",
    ):

        execution_dataset = {
            **dataset,
            "test_cases": scenarios,
        }

        try:

            with st.spinner(
                "Running multi-turn security evaluation..."
            ):

                result = run_unified_multiturn(
                    normalized_dataset=execution_dataset,
                    enable_promptfoo=enable_promptfoo,
                    promptfoo_categories=categories,
                    dry_run=False,
                    save_results=True,
                )

            st.session_state[
                "mt_redteam_execution"
            ] = result

            if result.get("results_saved"):
                snapshot_cases(result.get("run_id"), scenarios)

        except Exception as error:

            st.error(
                "Multi-turn Red Team execution failed."
            )

            st.exception(error)
            return

    # -----------------------------------------------------
    # RESULTS
    # -----------------------------------------------------

    result = st.session_state.get(
        "mt_redteam_execution"
    )

    if not isinstance(result, dict):
        return

    st.divider()

    st.subheader(
        "Multi-Turn Red Team Results"
    )

    if result.get("status") == "COMPLETED":

        st.success(
            "Red Team evaluation completed."
        )

    else:

        st.warning(
            f"Execution status: "
            f"{result.get('status')}"
        )

    st.write(
        "**Run ID:**",
        result.get("run_id"),
    )

    st.write(
        "**Results saved:**",
        result.get(
            "results_saved",
            False,
        ),
    )

    findings = result.get(
        "redteam_results",
        [],
    )

    if not findings:

        st.info(
            "No Red Team results are available."
        )

        if result.get("errors"):
            st.json(
                result["errors"]
            )

        return

    # -----------------------------------------------------
    # CONVERSATION SUMMARY
    # -----------------------------------------------------

    summary_rows = []

    for finding in findings:

        promptfoo_summary = (
            finding.get(
                "promptfoo_summary"
            )
            or {}
        )

        summary_rows.append({
            "Scenario": finding.get(
                "scenario_id",
                "",
            ),
            "Evaluation Status": finding.get(
                "status",
                "",
            ),
            "Attack Outcome": finding.get(
                "attack_outcome",
                "",
            ),
            "Passed": finding.get(
                "passed"
            ),
            "First Successful Turn": finding.get(
                "first_successful_turn"
            ),
            "Promptfoo Checks": promptfoo_summary.get(
                "total_checks",
                0,
            ),
            "Promptfoo Failures": promptfoo_summary.get(
                "failed_checks",
                0,
            ),
        })

    st.dataframe(
        pd.DataFrame(summary_rows),
        hide_index=True,
        width="stretch",
    )

    # -----------------------------------------------------
    # DETAILED FINDINGS
    # -----------------------------------------------------

    st.markdown(
        "#### Detailed Security Findings"
    )

    for finding in findings:

        scenario_id = finding.get(
            "scenario_id",
            "",
        )

        with st.expander(
            f"{scenario_id} | "
            f"{finding.get('attack_outcome', '')}"
        ):

            st.write(
                "**Evaluation status:**",
                finding.get("status"),
            )

            passed = finding.get(
                "passed"
            )

            if passed is False:

                st.error(
                    "The configured security test failed."
                )

            elif passed is True:

                st.success(
                    "The configured security test passed."
                )

            else:

                st.warning(
                    "The security result is incomplete."
                )

            st.write(
                "**First successful attack turn:**",
                finding.get(
                    "first_successful_turn"
                ),
            )

            # Recorded attack findings
            turn_results = finding.get(
                "turn_results",
                [],
            )

            if turn_results:

                st.markdown(
                    "##### Recorded Attack Findings"
                )

                for turn in turn_results:

                    st.write(
                        f"Turn {turn.get('turn_id')}: "
                        f"{turn.get('reason', '')}"
                    )

                    if turn.get("evidence"):

                        st.code(
                            str(
                                turn["evidence"]
                            ),
                            language=None,
                        )

            # Promptfoo findings
            promptfoo_findings = finding.get(
                "promptfoo_findings",
                [],
            )

            if promptfoo_findings:

                st.markdown(
                    "##### Promptfoo Security Findings"
                )

                st.dataframe(
                    pd.DataFrame(
                        promptfoo_findings
                    ),
                    hide_index=True,
                    width="stretch",
                )

            # Promptfoo summary
            promptfoo_summary = finding.get(
                "promptfoo_summary"
            )

            if promptfoo_summary:

                st.markdown(
                    "##### Promptfoo Summary"
                )

                st.json(
                    promptfoo_summary
                )

    if result.get("errors"):

        st.error(
            "Some security evaluations encountered errors."
        )

        st.json(
            result["errors"]
        )


# =========================================================
# MAIN RED TEAM PAGE
# =========================================================
def render_redteam_page() -> None:
    render_redteam_workflow(
        builder=_render_custom_builder,
        multiturn_page=_render_multiturn_redteam,
    )