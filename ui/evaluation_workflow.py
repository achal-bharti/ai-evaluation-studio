"""AI Evaluation workspace.

Steps: Setup -> Custom Metrics -> Run -> Dashboard -> Run History.

Setup shows one row per test case with a checkbox. Under each ticked case
the user picks that case's own metrics. Existing engines are reused.
"""

from __future__ import annotations

import math
import time
from copy import deepcopy
from typing import Any, Callable

import pandas as pd
import streamlit as st

from evaluation.metrics.catalog import METRIC_CATALOG
from ui.metric_thresholds import (
    apply_custom_pass_scores,
    custom_pass_score,
    render_pass_scores,
)
from ui.run_snapshot import snapshot_cases


SECTIONS = ["Setup", "Custom Metrics", "Run", "Dashboard", "Run History"]
COPILOT = "GitHub Copilot CLI"
PROVIDERS = [COPILOT, "Gemini", "Groq"]
AGGREGATIONS = [
    "Mean",
    "Median",
    "Minimum",
    "Majority Pass",
    "All Runs Pass",
]
CONFIRM_ABOVE = 20
PAGE_SIZE = 10

ENGINE_LABELS = {
    "deepeval": "Standard metric",
    "custom_llm_judge": "Custom metric",
    "langsmith_local": "Conversation metric",
}


# ---------------------------------------------------------------
# Small helpers
# ---------------------------------------------------------------

def _text(value: Any) -> str:
    return "" if value is None else str(value).strip()


def _mem() -> dict[str, Any]:
    """Choices that must survive moving between steps."""
    return st.session_state.setdefault("ew_memory", {})


def _restore(key: str, default: Any) -> None:
    if key not in st.session_state:
        st.session_state[key] = _mem().get(key, default)


def _remember(key: str) -> None:
    _mem()[key] = st.session_state.get(key)


def _goto(section: str) -> None:
    st.session_state["ew_section_pending"] = section


def _k_chk(case_id: str) -> str:
    return f"ew_chk_{case_id}"


def _k_met(case_id: str) -> str:
    return f"ew_met_{case_id}"


def _clean_state(key: str, valid: Any) -> None:
    if key in st.session_state:
        st.session_state[key] = [
            item for item in st.session_state[key] if item in valid
        ]


# ---------------------------------------------------------------
# Data sources
# ---------------------------------------------------------------

def _quality_cases() -> list[dict[str, Any]]:
    dataset = st.session_state.get("unified_selected_dataset")

    if not isinstance(dataset, dict):
        return []

    return [
        case
        for case in dataset.get("test_cases", [])
        if isinstance(case, dict)
        and case.get("test_suite") == "quality"
        and case.get("mode") in {"single_turn", "multi_turn"}
    ]


def _has_responses(case: dict[str, Any]) -> bool:
    turns = case.get("turns") or []

    return bool(turns) and all(
        _text(turn.get("actual_output"))
        for turn in turns
        if isinstance(turn, dict)
    )


def _ready_cases() -> dict[str, dict[str, Any]]:
    return {
        str(case["id"]): case
        for case in _quality_cases()
        if _has_responses(case)
    }


def _first_text(case: dict[str, Any]) -> str:
    turns = case.get("turns") or []

    if turns and isinstance(turns[0], dict):
        return _text(turns[0].get("user_input"))

    return ""


def _row_label(case: dict[str, Any]) -> str:
    if case.get("mode") == "multi_turn":
        goal = _text(case.get("conversation_goal")) or _first_text(case)
        return (
            f"**{case['id']}** · multi-turn · "
            f"{len(case.get('turns') or [])} turns · {goal[:80]}"
        )

    return f"**{case['id']}** · single-turn · {_first_text(case)[:90]}"


def _csv_selected() -> bool:
    """True only when real CSV quality cases are selected.

    The Guardrails and Red Teaming pages also see single-turn JSON cases,
    so the shared selected_dataset() can't be used to detect a CSV here.
    """
    dataset = st.session_state.get("dataset")
    ids = {str(i) for i in st.session_state.get("selected_ids", [])}

    if not isinstance(dataset, pd.DataFrame) or dataset.empty or not ids:
        return False

    if "id" not in dataset.columns:
        return False

    rows = dataset[dataset["id"].astype(str).isin(ids)]

    if "test_suite" in rows.columns:
        suite = rows["test_suite"].fillna("").astype(str).str.strip().str.lower()
        rows = rows[suite.eq("quality")]

    return not rows.empty


def _active_source() -> str | None:
    has_json = bool(_quality_cases())
    has_csv = _csv_selected()

    if has_json and has_csv:
        choice = st.radio(
            "Data source",
            ["Unified JSON dataset", "CSV dataset"],
            horizontal=True,
            key="ew_source",
            help="Both kinds of data are selected. Choose which one to evaluate.",
        )
        return "json" if choice.startswith("Unified") else "csv"

    if has_json:
        return "json"

    if has_csv:
        return "csv"

    return None


def _empty_state() -> None:
    st.info(
        "No test cases are selected yet. Open Datasets, upload a file "
        "that already contains chatbot responses, and select the cases "
        "you want to evaluate."
    )


# ---------------------------------------------------------------
# Metric options
# ---------------------------------------------------------------

def _metric_settings() -> dict[str, Any]:
    settings = deepcopy(METRIC_CATALOG)
    current = st.session_state.get("metric_settings")

    if isinstance(current, dict):
        for name, config in current.items():
            if isinstance(config, dict):
                settings[name] = {**settings.get(name, {}), **config}

    return settings


def _single_options(
    settings: dict[str, Any],
) -> tuple[list[str], dict[str, dict[str, Any]]]:
    predefined = [
        name
        for name, config in settings.items()
        if config.get("enabled", True)
    ]

    custom: dict[str, dict[str, Any]] = {}

    try:
        from evaluation.custom.metric_registry import CustomMetricRegistry

        for metric in CustomMetricRegistry().list_metrics(
            evaluation_mode="single_turn",
            enabled_only=True,
        ):
            custom[metric["metric_id"]] = metric

    except Exception as error:
        st.warning(f"Custom metrics could not be loaded: {error}")

    return predefined, custom


def _multi_options() -> dict[str, dict[str, Any]]:
    try:
        from evaluation.multi_turn.metric_registry import (
            MultiTurnMetricRegistry,
        )

        return {
            metric["metric_id"]: metric
            for metric in MultiTurnMetricRegistry().list_all_metrics(
                enabled_only=True
            )
        }

    except Exception as error:
        st.warning(f"Conversation metrics could not be loaded: {error}")
        return {}


def _multi_name(options: dict[str, dict[str, Any]], metric_id: str) -> str:
    metric = options.get(metric_id, {})
    name = metric.get("name", metric_id)

    return f"{name} (custom)" if metric.get("source") == "custom" else name


def _missing_fields(
    case: dict[str, Any],
    metric: str,
    settings: dict[str, Any],
) -> list[str]:
    required = settings.get(metric, {}).get("required_fields", [])
    turns = case.get("turns") or [{}]
    turn = turns[0] if isinstance(turns[0], dict) else {}

    values = {
        "input": turn.get("user_input"),
        "actual_output": turn.get("actual_output"),
        "expected_output": turn.get("expected_output"),
        "context": turn.get("reference_context")
        or case.get("reference_context"),
    }

    return [field for field in required if not _text(values.get(field))]


# ---------------------------------------------------------------
# Plan (what will be run)
# ---------------------------------------------------------------

def _default_metrics(
    case: dict[str, Any],
    predefined: list[str],
    custom: dict[str, Any],
    multi_options: dict[str, Any],
) -> list[str]:
    plan = (case.get("evaluation_plan") or {}).get("quality") or []

    if case.get("mode") == "multi_turn":
        chosen = [m for m in plan if m in multi_options]
        return chosen or [
            m
            for m in ("context_retention", "conversation_relevancy")
            if m in multi_options
        ]

    chosen = [m for m in plan if m in predefined or m in custom]
    return chosen or [m for m in ("Correctness",) if m in predefined]


def _seed_memory(
    cases: dict[str, dict[str, Any]],
    predefined: list[str],
    custom: dict[str, Any],
    multi_options: dict[str, Any],
) -> None:
    """Give every case a starting tick and metric list, once."""
    memory = _mem()

    for case_id, case in cases.items():
        memory.setdefault(_k_chk(case_id), True)
        memory.setdefault(
            _k_met(case_id),
            _default_metrics(case, predefined, custom, multi_options),
        )


def _collect_plan(cases: dict[str, dict[str, Any]]) -> dict[str, Any]:
    settings = _metric_settings()
    predefined, custom = _single_options(settings)
    multi_options = _multi_options()
    _seed_memory(cases, predefined, custom, multi_options)
    memory = _mem()

    selected = [i for i in cases if memory.get(_k_chk(i), True)]
    single: dict[str, dict[str, list[str]]] = {}
    multi: dict[str, list[str]] = {}
    skipped: list[str] = []

    for case_id in selected:
        chosen = list(memory.get(_k_met(case_id), []))

        if cases[case_id].get("mode") == "single_turn":
            pre = [m for m in chosen if m in predefined]
            cus = [m for m in chosen if m in custom]

            if pre or cus:
                single[case_id] = {"pre": pre, "cus": cus}
            else:
                skipped.append(case_id)

        else:
            metrics = [m for m in chosen if m in multi_options]

            if metrics:
                multi[case_id] = metrics
            else:
                skipped.append(case_id)

    return {
        "selected": selected,
        "single": single,
        "multi": multi,
        "skipped": skipped,
    }


def _config() -> dict[str, Any]:
    memory = _mem()

    return {
        "provider": memory.get("ew_provider", COPILOT),
        "model": _text(memory.get("ew_model")) or None,
        "reps": int(memory.get("ew_reps", 1)),
        "agg": memory.get("ew_agg", "Mean"),
        "instab": float(memory.get("ew_instab", 0.15)),
    }


def _units(plan: dict[str, Any], reps: int) -> tuple[int, int, int]:
    pre = sum(len(item["pre"]) for item in plan["single"].values()) * reps
    cus = sum(len(item["cus"]) for item in plan["single"].values()) * reps
    multi = sum(len(item) for item in plan["multi"].values())

    return pre, cus, multi


# ---------------------------------------------------------------
# Step 1: Setup
# ---------------------------------------------------------------

def _bulk(case_ids: list[str], value: bool) -> None:
    memory = _mem()

    for case_id in case_ids:
        st.session_state[_k_chk(case_id)] = value
        memory[_k_chk(case_id)] = value


def _apply_defaults(pairs: list[tuple[str, str]]) -> None:
    memory = _mem()
    single = list(st.session_state.get("ew_def_single", []))
    multi = list(st.session_state.get("ew_def_multi", []))

    for case_id, mode in pairs:
        values = list(multi if mode == "multi_turn" else single)
        st.session_state[_k_met(case_id)] = values
        memory[_k_met(case_id)] = values


def _render_setup(legacy_setup: Callable[[], None] | None) -> None:
    source = _active_source()

    if source is None:
        _empty_state()
        return

    if source == "csv":
        if legacy_setup is None:
            st.info("CSV setup is not available.")
            return

        st.caption("A CSV dataset is selected, so the classic CSV setup is shown.")
        legacy_setup()
        return

    all_cases = _quality_cases()
    ready = _ready_cases()
    missing = [
        str(case["id"]) for case in all_cases if not _has_responses(case)
    ]

    if missing:
        st.warning(
            f"{len(missing)} selected case(s) have no chatbot response "
            f"and cannot be evaluated: {', '.join(missing[:8])}"
            + (" ..." if len(missing) > 8 else "")
        )

    if not ready:
        st.info("None of the selected quality cases contain chatbot responses.")
        return

    settings = _metric_settings()
    predefined, custom = _single_options(settings)
    multi_options = _multi_options()
    single_opts = predefined + list(custom)
    multi_opts = list(multi_options)
    _seed_memory(ready, predefined, custom, multi_options)
    memory = _mem()

    def single_name(metric: str) -> str:
        if metric in custom:
            return f"{custom[metric]['name']} (custom)"
        return metric

    def multi_label(metric: str) -> str:
        return _multi_name(multi_options, metric)

    # -- 1. Test cases and metrics ----------------------------------

    st.markdown("#### 1. Choose test cases and metrics")
    st.caption(
        "Tick the test cases to evaluate. Under each ticked case, "
        "choose the metrics for that case."
    )

    f1, f2 = st.columns([1, 2])
    kind = f1.radio(
        "Show",
        ["All", "Single-turn", "Multi-turn"],
        horizontal=True,
        key="ew_filter_type",
    )
    search = f2.text_input(
        "Search",
        key="ew_search",
        placeholder="Search by ID or question",
    ).strip().casefold()

    shown = []

    for case_id, case in ready.items():
        mode_ok = (
            kind == "All"
            or (kind == "Single-turn" and case["mode"] == "single_turn")
            or (kind == "Multi-turn" and case["mode"] == "multi_turn")
        )
        text_ok = not search or search in (
            f"{case_id} {_first_text(case)} "
            f"{_text(case.get('conversation_goal'))}"
        ).casefold()

        if mode_ok and text_ok:
            shown.append(case_id)

    b1, b2, b3 = st.columns([1, 1, 2])
    b1.button(
        "Select all shown",
        on_click=_bulk,
        args=(shown, True),
        key="ew_sel_all",
        disabled=not shown,
    )
    b2.button(
        "Clear shown",
        on_click=_bulk,
        args=(shown, False),
        key="ew_sel_none",
        disabled=not shown,
    )
    counter = b3.empty()

    with st.expander("Apply the same metrics to many test cases"):
        _restore(
            "ew_def_single",
            [m for m in ("Correctness",) if m in predefined],
        )
        _clean_state("ew_def_single", single_opts)
        st.multiselect(
            "Metrics for single-turn cases",
            single_opts,
            format_func=single_name,
            key="ew_def_single",
            help="Standard and custom metrics that score a single answer.",
        )
        _remember("ew_def_single")

        _restore(
            "ew_def_multi",
            [
                m
                for m in ("context_retention", "conversation_relevancy")
                if m in multi_options
            ],
        )
        _clean_state("ew_def_multi", multi_opts)
        st.multiselect(
            "Metrics for multi-turn cases",
            multi_opts,
            format_func=multi_label,
            key="ew_def_multi",
            help="Metrics that judge a whole conversation.",
        )
        _remember("ew_def_multi")

        ticked = [
            (case_id, ready[case_id]["mode"])
            for case_id in ready
            if memory.get(_k_chk(case_id), True)
        ]
        st.button(
            f"Apply to the {len(ticked)} ticked test case(s)",
            on_click=_apply_defaults,
            args=(ticked,),
            key="ew_apply_defaults",
            disabled=not ticked,
        )
        st.caption("You can still change any single case afterwards.")

    pages = max(1, math.ceil(len(shown) / PAGE_SIZE))

    if st.session_state.get("ew_page", 1) > pages:
        st.session_state["ew_page"] = pages

    if pages > 1:
        page = st.number_input(
            f"Page (1 to {pages}, {PAGE_SIZE} test cases per page)",
            min_value=1,
            max_value=pages,
            step=1,
            key="ew_page",
        )
    else:
        page = 1

    page_ids = shown[(page - 1) * PAGE_SIZE : page * PAGE_SIZE]

    if not shown:
        st.info("No test cases match the current filter.")

    for case_id in page_ids:
        case = ready[case_id]
        check_key = _k_chk(case_id)

        if check_key not in st.session_state:
            st.session_state[check_key] = memory.get(check_key, True)

        st.checkbox(_row_label(case), key=check_key)
        _remember(check_key)

        if not st.session_state[check_key]:
            continue

        metric_key = _k_met(case_id)

        if metric_key not in st.session_state:
            st.session_state[metric_key] = memory.get(metric_key, [])

        is_multi = case["mode"] == "multi_turn"
        options = multi_opts if is_multi else single_opts
        _clean_state(metric_key, options)

        _, body = st.columns([0.04, 0.96])
        body.multiselect(
            f"Metrics for {case_id}",
            options,
            format_func=multi_label if is_multi else single_name,
            key=metric_key,
            label_visibility="collapsed",
            placeholder="Choose metrics for this test case",
        )
        _remember(metric_key)

    chosen_count = sum(
        1 for case_id in ready if memory.get(_k_chk(case_id), True)
    )
    counter.caption(
        f"{chosen_count} of {len(ready)} test cases ticked"
        + (f" | {len(shown)} shown" if len(shown) != len(ready) else "")
    )

    # -- 2. Pass scores ----------------------------------------------

    st.markdown("#### 2. Set pass scores")
    st.caption(
        "A response passes a metric when its score is at least the pass "
        "score. A higher score is stricter. Only the metrics you picked "
        "above are shown."
    )

    picked = _collect_plan(ready)
    used_standard = list(
        dict.fromkeys(m for item in picked["single"].values() for m in item["pre"])
    )
    used_custom = {
        m: custom[m]
        for m in dict.fromkeys(m for item in picked["single"].values() for m in item["cus"])
    }
    used_conversation = {
        m: multi_options[m]
        for m in dict.fromkeys(m for metrics in picked["multi"].values() for m in metrics)
        if m in multi_options
    }
    render_pass_scores(
        names=used_standard, custom=used_custom, fixed=used_conversation
    )

    # -- 3. Judge ----------------------------------------------------

    st.markdown("#### 3. Choose the judge")

    _restore("ew_provider", COPILOT)
    provider = st.selectbox(
        "Judge",
        PROVIDERS,
        key="ew_provider",
        help=(
            "The model that scores the answers. Use a different model "
            "from the one that produced the chatbot responses."
        ),
    )
    _remember("ew_provider")

    if provider != COPILOT:
        _restore("ew_model", "")
        st.text_input(f"{provider} model", key="ew_model")
        _remember("ew_model")

    with st.expander("Advanced options"):
        _restore("ew_reps", 1)
        st.selectbox(
            "Runs per metric",
            [1, 3, 5],
            key="ew_reps",
            help="Repeat each evaluation to check the score is stable.",
        )
        _remember("ew_reps")

        _restore("ew_agg", "Mean")
        st.selectbox(
            "How to combine repeated runs",
            AGGREGATIONS,
            key="ew_agg",
        )
        _remember("ew_agg")

        _restore("ew_instab", 0.15)
        st.number_input(
            "Instability threshold",
            min_value=0.0,
            max_value=1.0,
            step=0.05,
            key="ew_instab",
            help="Scores that vary more than this across runs are flagged.",
        )
        _remember("ew_instab")

    # -- Summary -----------------------------------------------------

    plan = _collect_plan(ready)
    cfg = _config()

    def with_score(metric: str, is_conversation: bool) -> str:
        """Metric name followed by the pass score it will be judged against."""
        if is_conversation:
            value = multi_options.get(metric, {}).get("threshold")
            label = multi_label(metric)
        elif metric in custom:
            value = custom_pass_score(custom[metric])
            label = single_name(metric)
        else:
            value = settings.get(metric, {}).get("threshold")
            label = single_name(metric)

        try:
            return f"{label} (pass at {float(value):.2f})"
        except (TypeError, ValueError):
            return label

    st.markdown("#### Summary")

    rows = []

    for case_id in plan["selected"]:
        case = ready[case_id]

        if case["mode"] == "single_turn":
            item = plan["single"].get(case_id, {"pre": [], "cus": []})
            names = [with_score(m, False) for m in item["pre"] + item["cus"]]
            kind_name = "Single-turn"
        else:
            names = [with_score(m, True) for m in plan["multi"].get(case_id, [])]
            kind_name = "Multi-turn"

        rows.append(
            {
                "Test case": case_id,
                "Type": kind_name,
                "Metrics": ", ".join(names) or "None selected",
                "Count": len(names),
            }
        )

    if rows:
        st.dataframe(pd.DataFrame(rows), hide_index=True, width="stretch")
    else:
        st.info("No test cases are ticked.")

    pre_units, cus_units, multi_units = _units(plan, cfg["reps"])
    total = pre_units + cus_units + multi_units

    c1, c2, c3 = st.columns(3)
    c1.metric("Test cases", len(plan["single"]) + len(plan["multi"]))
    c2.metric("Metric evaluations", total)
    c3.metric("Judge", provider)

    if plan["skipped"]:
        st.warning(
            "Ticked cases with no metric will be skipped: "
            + ", ".join(plan["skipped"])
        )

    notes = []

    for case_id, item in plan["single"].items():
        for metric in item["pre"]:
            gaps = _missing_fields(ready[case_id], metric, settings)

            if gaps:
                notes.append(f"{case_id}: {metric} needs {', '.join(gaps)}")

    if notes:
        with st.expander(f"{len(notes)} case(s) may not be scored"):
            st.caption("These metrics need data this case does not contain.")
            for note in notes:
                st.write(note)

    left, right = st.columns(2)

    left.button(
        "Create a custom metric",
        on_click=_goto,
        args=("Custom Metrics",),
        key="ew_goto_custom",
    )

    if total:
        right.button(
            "Continue to Run",
            on_click=_goto,
            args=("Run",),
            type="primary",
            key="ew_goto_run",
        )


# ---------------------------------------------------------------
# Step 2: Custom Metrics
# ---------------------------------------------------------------

def _render_custom_metrics(page: Callable[[], None] | None) -> None:
    if page is not None:
        page()
        return

    try:
        from evaluation.custom.metric_schema import VALID_REQUIRED_FIELDS
        from evaluation.custom.metric_store import CustomMetricStore

        store = CustomMetricStore()
        metrics = store.list_metrics()

    except Exception as error:
        st.error("Custom metrics could not be loaded.")
        st.caption(str(error))
        return

    st.markdown("#### Your custom metrics")
    st.caption(
        "A custom metric is a question the judge answers about a response, "
        "written in plain English. Saved metrics appear in Setup."
    )

    by_id = {m["metric_id"]: m for m in metrics}

    if not by_id:
        st.info("No custom metrics yet. Create one below.")

    else:
        st.dataframe(
            pd.DataFrame(
                [
                    {
                        "Name": m["name"],
                        "Applies to": (
                            "Single-turn"
                            if m["evaluation_mode"] == "single_turn"
                            else "Multi-turn"
                        ),
                        "Pass at": m["threshold"],
                        "Enabled": "Yes" if m.get("enabled", True) else "No",
                    }
                    for m in metrics
                ]
            ),
            hide_index=True,
            width="stretch",
        )

        pick = st.selectbox(
            "Manage a metric",
            list(by_id),
            format_func=lambda item: by_id[item]["name"],
            key="ew_cm_manage",
        )
        chosen = by_id[pick]
        c1, c2, c3 = st.columns(3)

        try:
            if c1.button(
                "Disable" if chosen.get("enabled", True) else "Enable",
                key="ew_cm_toggle",
                width="stretch",
            ):
                store.set_enabled(pick, not chosen.get("enabled", True))
                st.rerun()

            if c2.button("Duplicate", key="ew_cm_dup", width="stretch"):
                store.duplicate_metric(pick)
                st.rerun()

            if c3.button("Delete", key="ew_cm_del", width="stretch"):
                st.session_state["ew_cm_confirm"] = pick

        except Exception as error:
            st.error(f"That action failed: {error}")

        if st.session_state.get("ew_cm_confirm") == pick:
            st.warning(
                f"Delete '{chosen['name']}'? Results from earlier runs "
                "are kept."
            )
            y, n = st.columns(2)

            if y.button("Yes, delete", key="ew_cm_yes", type="primary"):
                store.delete_metric(pick)
                st.session_state.pop("ew_cm_confirm", None)
                st.rerun()

            if n.button("Cancel", key="ew_cm_no"):
                st.session_state.pop("ew_cm_confirm", None)
                st.rerun()

    st.divider()
    st.markdown("#### Create or edit a metric")

    edit = st.selectbox(
        "Create new or edit an existing metric",
        ["new"] + list(by_id),
        format_func=lambda item: (
            "Create a new metric" if item == "new" else by_id[item]["name"]
        ),
        key="ew_cm_edit",
    )
    existing = by_id.get(edit)
    suffix = edit

    mode_labels = {"single_turn": "Single-turn", "multi_turn": "Multi-turn"}
    mode = st.radio(
        "This metric judges",
        list(mode_labels),
        format_func=mode_labels.get,
        index=0
        if not existing or existing["evaluation_mode"] == "single_turn"
        else 1,
        horizontal=True,
        disabled=existing is not None,
        key=f"ew_cm_mode_{suffix}",
        help="A single answer, or a whole conversation. Cannot be changed later.",
    )

    fields = sorted(VALID_REQUIRED_FIELDS[mode])
    default_fields = (
        ["input", "actual_output"] if mode == "single_turn" else ["turns"]
    )

    with st.form(f"ew_cm_form_{suffix}", clear_on_submit=existing is None):
        name = st.text_input(
            "Metric name",
            value=existing["name"] if existing else "",
            placeholder="Example: Response Clarity",
        )
        description = st.text_input(
            "Short description",
            value=existing.get("description", "") if existing else "",
        )
        instructions = st.text_area(
            "What should the judge check?",
            value=existing["instructions"] if existing else "",
            height=140,
            placeholder=(
                "Example: Is the answer clear, short and easy to understand?"
            ),
        )

        level = "response"

        if mode == "multi_turn":
            old_level = (
                existing["evaluation_level"] if existing else "conversation"
            )
            level = st.selectbox(
                "Judge each turn or the whole conversation?",
                ["conversation", "turn"],
                index=0 if old_level == "conversation" else 1,
            )

        with st.expander("Advanced"):
            required = st.multiselect(
                "Data the judge needs",
                fields,
                default=[
                    f
                    for f in (
                        existing["required_fields"]
                        if existing
                        else default_fields
                    )
                    if f in fields
                ],
                help="A case missing any of these is not scored.",
            )
            threshold = st.slider(
                "Passing score",
                0.0,
                1.0,
                float(existing["threshold"]) if existing else 0.7,
                0.05,
            )
            enabled = st.checkbox(
                "Enabled",
                value=existing.get("enabled", True) if existing else True,
            )

        submitted = st.form_submit_button("Save metric", type="primary")

    if submitted:
        config = {
            "metric_id": existing["metric_id"] if existing else "",
            "name": name,
            "description": description,
            "evaluation_mode": mode,
            "evaluation_level": level,
            "evaluation_method": "llm_judge",
            "instructions": instructions,
            "required_fields": required,
            "threshold": threshold,
            "enabled": enabled,
        }

        try:
            saved = store.save_metric(config)
            st.success(f"Saved '{saved['name']}'.")
            st.rerun()

        except Exception as error:
            st.error(f"The metric was not saved: {error}")


# ---------------------------------------------------------------
# Step 3: Run
# ---------------------------------------------------------------

def _execute(
    plan: dict[str, Any],
    cases: dict[str, dict[str, Any]],
    settings: dict[str, Any],
    cfg: dict[str, Any],
    report: Callable[[int, int, str], None],
) -> dict[str, Any]:
    from core.run_store import RunStore, create_run_id

    started = time.time()
    errors: list[dict[str, Any]] = []

    reps = cfg["reps"]
    pre_units, cus_units, multi_units = _units(plan, reps)
    total = max(pre_units + cus_units + multi_units, 1)
    done = 0
    run_id = None
    deepeval_result = None

    pre_cases = []

    for case_id, item in plan["single"].items():
        if item["pre"]:
            case = deepcopy(cases[case_id])
            case["evaluation_plan"] = {"quality": list(item["pre"])}
            pre_cases.append(case)

    if pre_cases:
        from evaluation.unified_runner import run_unified_deepeval

        def on_progress(current: int, _total: int, result: dict) -> None:
            report(
                min(current, pre_units),
                total,
                f"{result.get('test_id', '')} | {result.get('metric', '')}",
            )

        try:
            deepeval_result = run_unified_deepeval(
                normalized_dataset={
                    "schema_version": "1.0",
                    "test_cases": pre_cases,
                },
                metric_settings=settings,
                judge_provider=cfg["provider"],
                judge_model=cfg["model"],
                repetitions=reps,
                aggregation_method=cfg["agg"],
                instability_threshold=cfg["instab"],
                progress_callback=on_progress,
            )
            run_id = deepeval_result.get("run_id")

        except Exception as error:
            errors.append({"step": "Standard metrics", "error": str(error)})

        done += pre_units
        report(done, total, "Standard metrics finished")

    if not run_id:
        run_id = create_run_id()
        RunStore(run_id=run_id)

    custom_ids = list(
        dict.fromkeys(
            metric
            for item in plan["single"].values()
            for metric in item["cus"]
        )
    )

    if custom_ids:
        try:
            from evaluation.custom.metric_registry import (
                CustomMetricRegistry,
            )
            from evaluation.custom.result_adapter import (
                combine_single_turn_results,
            )
            from evaluation.custom.result_store import (
                CustomMetricResultStore,
            )
            from evaluation.custom.unified_single_turn_runner import (
                _run_custom_repetitions,
            )
            from providers.copilot_cli import CopilotCLI

            configs = apply_custom_pass_scores(
                {
                    item["metric_id"]: item
                    for item in CustomMetricRegistry().resolve_metrics(
                        custom_ids, "single_turn"
                    )
                }
            )
            judge = CopilotCLI().generate
            records: list[dict[str, Any]] = []

            for metric_id in custom_ids:
                chosen = [
                    case_id
                    for case_id, item in plan["single"].items()
                    if metric_id in item["cus"]
                ]

                try:
                    result = _run_custom_repetitions(
                        cases=[cases[case_id] for case_id in chosen],
                        metric_configs=[configs[metric_id]],
                        judge_generate=judge,
                        repetitions=reps,
                        aggregation_method=cfg["agg"],
                    )
                    records.extend(result["results"])

                except Exception as error:
                    errors.append(
                        {
                            "step": f"Custom metric {metric_id}",
                            "error": str(error),
                        }
                    )

                done += len(chosen) * reps
                report(done, total, f"Custom metric {configs[metric_id]['name']}")

            if records:
                CustomMetricResultStore(run_id).save_results(
                    combine_single_turn_results(
                        custom_results=records,
                        judge_provider=cfg["provider"],
                    )
                )

        except Exception as error:
            errors.append({"step": "Custom metrics", "error": str(error)})
            done += cus_units

    if plan["multi"]:
        try:
            from core.unified_orchestrator import run_unified_multiturn

            conversations = []

            for case_id, metrics in plan["multi"].items():
                case = deepcopy(cases[case_id])
                case["evaluation_plan"] = {"quality": list(metrics)}
                conversations.append(case)

            result = run_unified_multiturn(
                normalized_dataset={
                    "schema_version": "1.0",
                    "test_cases": conversations,
                },
                dry_run=False,
                save_results=True,
                run_id=run_id,
            )
            errors.extend(
                {"step": "Conversation metrics", "error": str(item)}
                for item in result.get("errors", [])
            )

        except Exception as error:
            errors.append(
                {"step": "Conversation metrics", "error": str(error)}
            )

        done += multi_units
        report(done, total, "Conversation metrics finished")

    st.session_state["current_run_id"] = run_id

    snapshot_cases(
        run_id,
        [cases[i] for i in [*plan["single"], *plan["multi"]] if i in cases],
    )

    if deepeval_result:
        st.session_state["results"] = deepeval_result.get(
            "aggregated_results"
        )
        st.session_state["raw_results"] = deepeval_result.get("raw_results")

    return {
        "run_id": run_id,
        "errors": errors,
        "seconds": round(time.time() - started, 1),
        "evaluations": total,
    }


def _render_run(legacy_run: Callable[[], None] | None) -> None:
    source = _active_source()

    if source is None:
        _empty_state()
        return

    if source == "csv":
        if legacy_run is None:
            st.info("CSV run is not available.")
            return

        st.caption("A CSV dataset is selected, so the classic CSV run is shown.")
        legacy_run()
        return

    ready = _ready_cases()
    plan = _collect_plan(ready)
    cfg = _config()
    pre_units, cus_units, multi_units = _units(plan, cfg["reps"])
    total = pre_units + cus_units + multi_units

    if not total:
        st.info("Nothing to run yet. Tick test cases and choose metrics in Setup.")
        st.button("Go to Setup", on_click=_goto, args=("Setup",), key="ew_back_setup")
        return

    uses_custom = bool(cus_units) or bool(multi_units)

    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Test cases", len(plan["single"]) + len(plan["multi"]))
    c2.metric("Metric evaluations", total)
    c3.metric("Judge", cfg["provider"])
    c4.metric("Runs per metric", cfg["reps"])

    blockers = []

    if uses_custom and cfg["provider"] != COPILOT:
        blockers.append(
            "Custom and conversation metrics currently use GitHub Copilot CLI. "
            "Change the judge in Setup, or remove those metrics."
        )

    if cfg["provider"] != COPILOT and not cfg["model"]:
        blockers.append(f"Enter a {cfg['provider']} model in Setup.")

    for item in blockers:
        st.error(item)

    confirmed = True

    if total > CONFIRM_ABOVE:
        confirmed = st.checkbox(
            f"I understand this will run {total} metric evaluations "
            "and may take several minutes.",
            key="ew_confirm",
        )

    last = st.session_state.get("ew_last_run")

    if last:
        st.caption(
            f"Last run: {last['run_id']} | {last['evaluations']} evaluations "
            f"in {last['seconds']} s | "
            + ("completed" if not last["errors"] else f"{len(last['errors'])} issue(s)")
        )

    if not st.button(
        "Run evaluation",
        type="primary",
        width="stretch",
        disabled=bool(blockers) or not confirmed,
        key="ew_run",
    ):
        return

    bar = st.progress(0.0)
    line = st.empty()

    def report(done: int, total_units: int, label: str) -> None:
        bar.progress(min(done / total_units, 1.0))
        line.write(f"{done} of {total_units} evaluations | {label}")

    try:
        outcome = _execute(plan, ready, _metric_settings(), cfg, report)

    except Exception as error:
        st.error("The evaluation could not be completed.")
        st.exception(error)
        return

    bar.progress(1.0)
    st.session_state["ew_last_run"] = outcome

    if outcome["errors"]:
        st.warning(
            f"Run {outcome['run_id']} finished with "
            f"{len(outcome['errors'])} issue(s). Other results were saved."
        )
        with st.expander("Issues"):
            for item in outcome["errors"]:
                st.write(f"{item['step']}: {item['error']}")
    else:
        st.success(f"Run {outcome['run_id']} completed.")

    st.button(
        "View results",
        on_click=_goto,
        args=("Dashboard",),
        type="primary",
        key="ew_view_results",
    )


# ---------------------------------------------------------------
# Steps 4 and 5: Dashboard and Run History
# ---------------------------------------------------------------

def _outcome(passed: Any, status: Any) -> str:
    if passed is not None and not pd.isna(passed):
        return "PASS" if bool(passed) else "FAIL"

    return "NOT EVALUATED"


def _color(value: str) -> str:
    if value == "PASS":
        return "color: #15803d; font-weight: 600"

    if value == "FAIL":
        return "color: #b91c1c; font-weight: 600"

    return "color: #a16207"


def _load_quality(run_id: str) -> pd.DataFrame:
    from core.unified_history import load_unified_history

    results = load_unified_history(run_id)["results"]

    if results.empty:
        return results

    return results[results["evaluation_type"] == "quality"].copy()


def _render_results(run_id: str, key: str) -> None:
    try:
        data = _load_quality(run_id)

    except Exception as error:
        st.error("This run's results could not be loaded.")
        st.caption(str(error))
        return

    if data.empty:
        st.info("This run has no quality results.")
        return

    view = pd.DataFrame(
        {
            "Test case": data["scenario_id"].astype(str).values,
            "Type": data["evaluation_mode"]
            .astype(str)
            .str.replace("_", "-")
            .values,
            "Metric": data["metric"].astype(str).values,
            "Result": [
                _outcome(p, s)
                for p, s in zip(data["passed"], data["status"])
            ],
            "Score": pd.to_numeric(data["score"], errors="coerce").values,
            "Threshold": pd.to_numeric(
                data["threshold"], errors="coerce"
            ).values,
            "Metric kind": data["engine"]
            .map(lambda e: ENGINE_LABELS.get(e, str(e)))
            .values,
            "Reason": data["reason"].astype(str).values,
        }
    )

    total = len(view)
    passed = int((view["Result"] == "PASS").sum())
    failed = int((view["Result"] == "FAIL").sum())
    unscored = total - passed - failed
    completed = passed + failed

    st.progress(completed / total if total else 0.0)
    st.caption(
        f"{completed} of {total} evaluations completed"
        + (f" | {unscored} not evaluated" if unscored else "")
    )

    c1, c2, c3, c4, c5 = st.columns(5)
    c1.metric("Evaluations", total)
    c2.metric("Passed", passed)
    c3.metric("Failed", failed)
    c4.metric("Not evaluated", unscored)
    average = view["Score"].mean()
    c5.metric(
        "Average score",
        "n/a" if pd.isna(average) else f"{average:.2f}",
    )

    if unscored:
        st.caption(
            "NOT EVALUATED means the judge could not produce a score, "
            "for example after a timeout. It does not mean the chatbot failed."
        )

    f1, f2 = st.columns(2)
    results_filter = f1.multiselect(
        "Result",
        ["PASS", "FAIL", "NOT EVALUATED"],
        default=["PASS", "FAIL", "NOT EVALUATED"],
        key=f"{key}_result",
    )
    metric_filter = f2.multiselect(
        "Metric",
        sorted(view["Metric"].unique()),
        default=sorted(view["Metric"].unique()),
        key=f"{key}_metric",
    )

    shown = view[
        view["Result"].isin(results_filter)
        & view["Metric"].isin(metric_filter)
    ]

    styler = shown.style
    apply_style = getattr(styler, "map", None) or styler.applymap

    st.dataframe(
        apply_style(_color, subset=["Result"]),
        hide_index=True,
        width="stretch",
        column_config={
            "Score": st.column_config.NumberColumn(format="%.2f"),
            "Threshold": st.column_config.NumberColumn(format="%.2f"),
        },
    )

    with st.expander("Score by metric"):
        summary = (
            view.groupby("Metric")
            .agg(
                Evaluations=("Result", "size"),
                Passed=("Result", lambda s: int((s == "PASS").sum())),
                Average_score=("Score", "mean"),
            )
            .reset_index()
        )
        st.dataframe(summary, hide_index=True, width="stretch")
        st.bar_chart(summary, x="Metric", y="Average_score")

    st.download_button(
        "Download table (CSV)",
        data=shown.to_csv(index=False).encode("utf-8-sig"),
        file_name=f"{run_id}_evaluation.csv",
        mime="text/csv",
        key=f"{key}_download",
    )


def _render_dashboard() -> None:
    run_id = st.session_state.get("current_run_id")

    if not run_id:
        st.info(
            "No run is open. Run an evaluation, or open a previous run "
            "from Run History."
        )
        return

    st.caption(f"Run: {run_id}")
    _render_results(str(run_id), "ew_dash")


def _open_run(run_id: str) -> None:
    st.session_state["current_run_id"] = run_id

    try:
        from ui.state import open_run

        open_run(run_id)
    except Exception:
        pass

    st.session_state["ew_section_pending"] = "Dashboard"


def _render_history(legacy_history: Callable[[], None] | None) -> None:
    from core.run_store import discover_runs

    runs = discover_runs()

    if not runs:
        st.info("No previous runs yet. Completed runs appear here.")
        return

    st.dataframe(pd.DataFrame(runs), hide_index=True, width="stretch")

    ids = [str(run["run_id"]) for run in runs]
    current = st.session_state.get("current_run_id")

    run_id = st.selectbox(
        "Run",
        ids,
        index=ids.index(current) if current in ids else 0,
        key="ew_history_run",
    )

    st.button(
        "Open in Dashboard",
        on_click=_open_run,
        args=(run_id,),
        key="ew_open_run",
    )

    st.divider()
    _render_results(run_id, "ew_hist")

    if legacy_history is not None:
        with st.expander("Advanced: resume an unfinished standard run"):
            legacy_history()


# ---------------------------------------------------------------
# Entry point
# ---------------------------------------------------------------

DESCRIPTIONS = {
    "Setup": "Tick the test cases to evaluate and choose metrics for each one.",
    "Custom Metrics": "Create your own metrics. Saved metrics appear in Setup.",
    "Run": "Start the evaluation and follow its progress.",
    "Dashboard": "Review how the current run performed.",
    "Run History": "Open earlier runs.",
}


def render_evaluation_workflow(
    legacy_setup: Callable[[], None] | None = None,
    legacy_run: Callable[[], None] | None = None,
    legacy_history: Callable[[], None] | None = None,
    custom_metrics_page: Callable[[], None] | None = None,
) -> None:
    pending = st.session_state.pop("ew_section_pending", None)

    if pending in SECTIONS:
        st.session_state["ew_section"] = pending

    section = st.radio(
        "Step",
        SECTIONS,
        horizontal=True,
        key="ew_section",
        label_visibility="collapsed",
    )

    st.caption(DESCRIPTIONS[section])
    st.divider()

    if section == "Setup":
        _render_setup(legacy_setup)
    elif section == "Custom Metrics":
        _render_custom_metrics(custom_metrics_page)
    elif section == "Run":
        _render_run(legacy_run)
    elif section == "Dashboard":
        _render_dashboard()
    else:
        _render_history(legacy_history)
