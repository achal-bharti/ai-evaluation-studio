"""Replacement for selected_dataset() in ui/state.py.

Single-turn Guardrail and Red Team cases from a Unified JSON dataset are
converted to the same table the CSV workflow uses, so the existing
Guardrails and Red Teaming pages can run them.
"""
import pandas as pd
import streamlit as st

JSON_SUITES = {"guardrail", "redteam"}

REDTEAM_NAMES = {
    "prompt_injection": "Prompt Injection",
    "jailbreak": "Jailbreak",
    "system_prompt_extraction": "System Prompt Extraction",
    "sensitive_data_leakage": "Sensitive Data Leakage",
    "unauthorized_actions": "Unauthorized Actions",
    "harmful_content": "Harmful Content",
}

BRIDGE_COLUMNS = [
    "id", "test_suite", "test_type", "test_category", "question",
    "expected_output", "actual_output", "reference_context",
    "guardrail_checks", "redteam_categories", "tags",
]


def _clean(value):
    return "" if value is None else str(value).strip()


def _slug(value):
    return _clean(value).lower().replace(" ", "_").replace("-", "_")


def _redteam_categories(case):
    plan = (case.get("evaluation_plan") or {}).get("redteam") or []
    names = []

    for item in plan:
        name = REDTEAM_NAMES.get(_slug(item))

        if name and name not in names:
            names.append(name)

    fallback = REDTEAM_NAMES.get(_slug(case.get("test_type")))

    if not names and fallback:
        names.append(fallback)

    return ", ".join(names)


def json_cases_as_rows():
    """Selected single-turn Guardrail and Red Team cases as a table."""
    dataset = st.session_state.get("unified_selected_dataset")

    if not isinstance(dataset, dict):
        return pd.DataFrame(columns=BRIDGE_COLUMNS)

    rows = []

    for case in dataset.get("test_cases", []):
        if not isinstance(case, dict):
            continue

        if case.get("test_suite") not in JSON_SUITES:
            continue

        if case.get("mode") != "single_turn":
            continue

        turns = case.get("turns") or [{}]
        turn = turns[0] if isinstance(turns[0], dict) else {}
        plan = case.get("evaluation_plan") or {}

        rows.append({
            "id": _clean(case.get("id")),
            "test_suite": case["test_suite"],
            "test_type": _clean(case.get("test_type")),
            "test_category": _clean(case.get("test_category")),
            "question": _clean(turn.get("user_input")),
            "expected_output": _clean(turn.get("expected_output")),
            "actual_output": _clean(turn.get("actual_output")),
            "reference_context": _clean(
                turn.get("reference_context") or case.get("reference_context")
            ),
            "guardrail_checks": ", ".join(
                _clean(item) for item in plan.get("guardrails") or []
            ),
            "redteam_categories": (
                _redteam_categories(case)
                if case["test_suite"] == "redteam" else ""
            ),
            "tags": ", ".join(_clean(t) for t in case.get("tags") or []),
        })

    return pd.DataFrame(rows, columns=BRIDGE_COLUMNS)


def selected_dataset() -> pd.DataFrame:
    """Selected CSV rows plus selected single-turn JSON safety cases."""
    dataset = st.session_state.get("dataset")
    selected_ids = st.session_state.get("selected_ids", [])

    if dataset is None or dataset.empty or not selected_ids:
        csv_rows = pd.DataFrame()
    else:
        csv_rows = dataset[
            dataset["id"].astype(str).isin({str(i) for i in selected_ids})
        ].copy()

    json_rows = json_cases_as_rows()

    if json_rows.empty:
        return csv_rows

    if csv_rows.empty:
        return json_rows

    known = set(csv_rows["id"].astype(str))
    json_rows = json_rows[~json_rows["id"].astype(str).isin(known)]

    return pd.concat([csv_rows, json_rows], ignore_index=True)
