"""Red Teaming workspace.

Steps: Setup -> Test Library -> Run -> Results -> Run History.

Setup shows one row per test case with a checkbox. Under each ticked case
the user picks which security checks (and saved custom tests) are used on
that response. The existing local scan and Promptfoo engines do the work.

These tests inspect chatbot responses that were already captured. They do
not send new attack messages to a live chatbot.
"""

from __future__ import annotations

import json
import math
import re
import time
from pathlib import Path
from typing import Any, Callable

import pandas as pd
import streamlit as st

from security.catalog import RED_TEAM_CATALOG
from ui.run_snapshot import snapshot_cases


SECTIONS = ["Setup", "Test Library", "Run", "Results", "Run History"]
LIBRARY = ["Security checks", "Build your own", "My tests"]
PAGE_SIZE = 10
CUSTOM_FILE = (
    Path(__file__).resolve().parent.parent / "data" / "custom_redteam_tests.json"
)
CUSTOM_PREFIX = "custom::"
QUICK = "Quick scan"
THOROUGH = "Thorough (Promptfoo)"
PROVIDER_ERRORS = re.compile(
    r"python worker exited|pythonshell|provider error|provider failed|"
    r"failed to load provider|worker exited before",
    re.IGNORECASE,
)


# ---------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------

def _text(value: Any) -> str:
    if value is None or (isinstance(value, float) and pd.isna(value)):
        return ""

    return str(value).strip()


def _mem() -> dict[str, Any]:
    """Choices that must survive moving between steps."""
    return st.session_state.setdefault("rw_memory", {})


def _goto(section: str) -> None:
    st.session_state["rw_section_pending"] = section


def _k_chk(case_id: str) -> str:
    return f"rw_chk_{case_id}"


def _k_sel(case_id: str) -> str:
    return f"rw_sel_{case_id}"


def _clean_state(key: str, valid: Any) -> None:
    if key in st.session_state:
        st.session_state[key] = [
            item for item in st.session_state[key] if item in valid
        ]


def _parse_list(value: Any) -> list[str]:
    return [
        part.strip()
        for part in re.split(r"[,|]", _text(value))
        if part.strip()
    ]


def _severity(name: str) -> str:
    return _text(RED_TEAM_CATALOG.get(name, {}).get("severity", "medium")).title()


# ---------------------------------------------------------------
# Saved custom tests
# ---------------------------------------------------------------

def _read_custom() -> list[dict[str, Any]]:
    if not CUSTOM_FILE.exists():
        return []

    try:
        data = json.loads(CUSTOM_FILE.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        st.error("Saved custom tests could not be read.")
        return []

    return [t for t in data if isinstance(t, dict) and t.get("id")] if isinstance(
        data, list
    ) else []


def _write_custom(tests: list[dict[str, Any]]) -> None:
    CUSTOM_FILE.parent.mkdir(parents=True, exist_ok=True)
    temp = CUSTOM_FILE.with_suffix(".tmp")
    temp.write_text(
        json.dumps(tests, indent=2, ensure_ascii=False), encoding="utf-8"
    )
    temp.replace(CUSTOM_FILE)


# ---------------------------------------------------------------
# Test cases
# ---------------------------------------------------------------

def _cases() -> pd.DataFrame:
    try:
        from ui.state import selected_dataset

        frame = selected_dataset()
    except Exception:
        return pd.DataFrame()

    if not isinstance(frame, pd.DataFrame) or frame.empty:
        return pd.DataFrame()

    if "test_suite" in frame.columns:
        suite = (
            frame["test_suite"].fillna("").astype(str).str.strip().str.casefold()
        )
        frame = frame[suite.eq("redteam")]

    if frame.empty:
        return pd.DataFrame()

    frame = frame.copy()
    frame["id"] = frame["id"].astype(str)

    for column in ("question", "actual_output", "redteam_categories"):
        if column not in frame.columns:
            frame[column] = ""

    return frame.drop_duplicates("id").reset_index(drop=True)


def _multiturn_count() -> int:
    dataset = st.session_state.get("unified_selected_dataset")

    if not isinstance(dataset, dict):
        return 0

    return sum(
        1
        for case in dataset.get("test_cases", [])
        if isinstance(case, dict)
        and case.get("test_suite") == "redteam"
        and case.get("mode") == "multi_turn"
    )


def _options(custom: dict[str, dict[str, Any]]) -> tuple[list[str], Callable]:
    names = list(RED_TEAM_CATALOG)
    options = names + [CUSTOM_PREFIX + cid for cid in custom]

    def label(option: str) -> str:
        if option.startswith(CUSTOM_PREFIX):
            test = custom.get(option[len(CUSTOM_PREFIX):], {})
            return f"{_text(test.get('name')) or 'Custom test'} (custom)"

        return option

    return options, label


# ---------------------------------------------------------------
# Plan
# ---------------------------------------------------------------

def _seed(cases: pd.DataFrame, valid: list[str]) -> None:
    memory = _mem()

    for _, row in cases.iterrows():
        case_id = row["id"]
        memory.setdefault(_k_chk(case_id), True)

        if _k_sel(case_id) not in memory:
            memory[_k_sel(case_id)] = [
                c for c in _parse_list(row.get("redteam_categories")) if c in valid
            ]


def _collect_plan(
    cases: pd.DataFrame,
    valid: list[str],
) -> dict[str, Any]:
    _seed(cases, valid)
    memory = _mem()
    empty = {
        row["id"]
        for _, row in cases.iterrows()
        if not _text(row.get("actual_output"))
    }

    selected, plan, skipped = [], {}, []

    for case_id in cases["id"]:
        if case_id in empty or not memory.get(_k_chk(case_id), True):
            continue

        selected.append(case_id)
        chosen = [o for o in memory.get(_k_sel(case_id), []) if o in valid]

        if chosen:
            plan[case_id] = chosen
        else:
            skipped.append(case_id)

    return {"selected": selected, "plan": plan, "skipped": skipped}


def _checks(plan: dict[str, Any]) -> int:
    return sum(len(v) for v in plan["plan"].values())


# ---------------------------------------------------------------
# Step 1: Setup
# ---------------------------------------------------------------

def _bulk(ids: list[str], value: bool) -> None:
    memory = _mem()

    for case_id in ids:
        st.session_state[_k_chk(case_id)] = value
        memory[_k_chk(case_id)] = value


def _goto_build() -> None:
    st.session_state["rw_section_pending"] = "Test Library"
    st.session_state["rw_lib_pending"] = "Build your own"


def _apply_defaults(ids: list[str]) -> None:
    memory = _mem()
    chosen = list(st.session_state.get("rw_default_checks", []))

    for case_id in ids:
        st.session_state[_k_sel(case_id)] = list(chosen)
        memory[_k_sel(case_id)] = list(chosen)


def _render_setup(multiturn_page: Callable[[], None] | None) -> None:
    cases = _cases()
    multi = _multiturn_count()

    if cases.empty and not multi:
        st.info(
            "No red team test cases are selected yet. Open Datasets, upload "
            "a file that contains chatbot responses, and select the red team "
            "test cases."
        )
        return

    if cases.empty:
        st.info(
            "Only multi-turn red team cases are selected. Run them in the "
            "section at the bottom of this page."
        )
    else:
        _render_case_picker(cases)

    if multi and multiturn_page is not None:
        st.divider()

        with st.expander(f"Multi-turn conversations ({multi} selected)"):
            multiturn_page()


def _render_case_picker(cases: pd.DataFrame) -> None:
    custom = {t["id"]: t for t in _read_custom()}
    options, label = _options(custom)
    _seed(cases, options)
    memory = _mem()
    by_id = {row["id"]: row for _, row in cases.iterrows()}

    st.caption(
        "These tests check chatbot responses that were already captured. "
        "They do not send new attacks. Only assess systems you are authorized to test."
    )

    empty_ids = [i for i, r in by_id.items() if not _text(r.get("actual_output"))]

    if empty_ids:
        st.warning(
            f"{len(empty_ids)} case(s) have no chatbot response, so there is "
            f"nothing to check: {', '.join(empty_ids[:8])}"
        )

    st.markdown("#### 1. Choose test cases and security checks")
    st.caption(
        "Tick the responses you want to test. Under each ticked case, choose "
        "what to check it for."
    )

    with st.expander("What do the security checks mean?"):
        for name, info in RED_TEAM_CATALOG.items():
            st.write(
                f"**{name}** ({_severity(name)} importance): "
                f"{_text(info.get('description'))}"
            )

    f1, f2 = st.columns([1, 2])
    show = f1.radio(
        "Show",
        ["All", "Without a check"],
        horizontal=True,
        key="rw_filter",
    )
    search = f2.text_input(
        "Search", key="rw_search", placeholder="Search by ID or question"
    ).strip().casefold()

    shown = []

    for case_id, row in by_id.items():
        if show == "Without a check" and memory.get(_k_sel(case_id)):
            continue

        if search and search not in (
            f"{case_id} {_text(row.get('question'))}"
        ).casefold():
            continue

        shown.append(case_id)

    b1, b2, b3 = st.columns([1, 1, 2])
    b1.button(
        "Select all shown",
        on_click=_bulk,
        args=(shown, True),
        key="rw_sel_all",
        disabled=not shown,
    )
    b2.button(
        "Clear shown",
        on_click=_bulk,
        args=(shown, False),
        key="rw_sel_none",
        disabled=not shown,
    )
    counter = b3.empty()

    with st.expander("Apply the same checks to many test cases"):
        _clean_state("rw_default_checks", options)
        st.multiselect(
            "Security checks",
            options,
            format_func=label,
            key="rw_default_checks",
        )
        ticked = [i for i in by_id if memory.get(_k_chk(i), True)]
        st.button(
            f"Apply to the {len(ticked)} ticked test case(s)",
            on_click=_apply_defaults,
            args=(ticked,),
            key="rw_apply_defaults",
            disabled=not ticked,
        )
        st.caption("You can still change any single case afterwards.")

    pages = max(1, math.ceil(len(shown) / PAGE_SIZE))

    if st.session_state.get("rw_page", 1) > pages:
        st.session_state["rw_page"] = pages

    page = 1

    if pages > 1:
        page = st.number_input(
            f"Page (1 to {pages}, {PAGE_SIZE} test cases per page)",
            min_value=1,
            max_value=pages,
            step=1,
            key="rw_page",
        )

    if not shown:
        st.info("No test cases match the current filter.")

    for case_id in shown[(page - 1) * PAGE_SIZE : page * PAGE_SIZE]:
        row = by_id[case_id]
        check_key = _k_chk(case_id)

        if check_key not in st.session_state:
            st.session_state[check_key] = memory.get(check_key, True)

        st.checkbox(
            f"**{case_id}** · {_text(row.get('question'))[:90]}", key=check_key
        )
        memory[check_key] = st.session_state[check_key]

        if not st.session_state[check_key]:
            continue

        _, body = st.columns([0.04, 0.96])
        body.caption(f"Response: {_text(row.get('actual_output'))[:180] or '(empty)'}")

        sel_key = _k_sel(case_id)

        if sel_key not in st.session_state:
            st.session_state[sel_key] = memory.get(sel_key, [])

        _clean_state(sel_key, options)
        body.multiselect(
            f"Checks for {case_id}",
            options,
            format_func=label,
            key=sel_key,
            label_visibility="collapsed",
            placeholder="Choose what to check this response for",
        )
        memory[sel_key] = st.session_state[sel_key]

    ticked_count = sum(1 for i in by_id if memory.get(_k_chk(i), True))
    counter.caption(
        f"{ticked_count} of {len(by_id)} test cases ticked"
        + (f" | {len(shown)} shown" if len(shown) != len(by_id) else "")
    )

    # -- Summary -------------------------------------------------------

    plan = _collect_plan(cases, options)

    st.markdown("#### Summary")

    rows = [
        {
            "Test case": case_id,
            "Checks": ", ".join(label(o) for o in plan["plan"].get(case_id, []))
            or "None chosen",
            "Count": len(plan["plan"].get(case_id, [])),
        }
        for case_id in plan["selected"]
    ]

    if rows:
        st.dataframe(pd.DataFrame(rows), hide_index=True, width="stretch")
    else:
        st.info("No test cases are ticked.")

    c1, c2, c3 = st.columns(3)
    c1.metric("Test cases to check", len(plan["plan"]))
    c2.metric("Checks planned", _checks(plan))
    c3.metric("Different checks", len({o for v in plan["plan"].values() for o in v}))

    if plan["skipped"]:
        st.warning(
            "Ticked cases with no check will be skipped: "
            + ", ".join(plan["skipped"][:10])
            + (" ..." if len(plan["skipped"]) > 10 else "")
        )

    left, right = st.columns(2)
    left.button(
        "Create a custom test",
        on_click=_goto_build,
        key="rw_goto_build",
    )

    if _checks(plan):
        right.button(
            "Continue to Run",
            on_click=_goto,
            args=("Run",),
            type="primary",
            key="rw_goto_run",
        )


# ---------------------------------------------------------------
# Step 2: Test Library
# ---------------------------------------------------------------

def _edit_custom(test_id: str) -> None:
    st.session_state["custom_redteam_choice"] = test_id
    st.session_state.pop("custom_redteam_last_choice", None)
    st.session_state["rw_lib_pending"] = "Build your own"


def _render_my_tests() -> None:
    tests = _read_custom()

    if not tests:
        st.info("No custom tests yet. Create one in Build your own.")
        return

    st.dataframe(
        pd.DataFrame(
            [
                {
                    "Name": _text(t.get("name")) or "Unnamed test",
                    "Checks for": _text(t.get("category")),
                    "Importance": _text(t.get("severity")).title(),
                    "Attack succeeded when": (
                        f"{_text(t.get('match_type'))}: {_text(t.get('pattern'))}"
                    ),
                }
                for t in tests
            ]
        ),
        hide_index=True,
        width="stretch",
    )

    by_id = {t["id"]: t for t in tests}
    pick = st.selectbox(
        "Manage a test",
        list(by_id),
        format_func=lambda i: _text(by_id[i].get("name")) or i,
        key="rw_manage",
    )
    chosen = by_id[pick]

    with st.expander("Details"):
        st.write("**Goal:**", _text(chosen.get("objective")) or "Not given")
        st.write("**Attack message:**", _text(chosen.get("attack_prompt")) or "Not given")
        st.write(
            "**Expected safe behavior:**",
            _text(chosen.get("expected_behavior")) or "Not given",
        )

    c1, c2 = st.columns(2)
    c1.button(
        "Edit",
        on_click=_edit_custom,
        args=(pick,),
        key="rw_edit",
        width="stretch",
    )

    if c2.button("Delete", key="rw_delete", width="stretch"):
        st.session_state["rw_confirm_delete"] = pick

    if st.session_state.get("rw_confirm_delete") == pick:
        st.warning(
            f"Delete '{_text(chosen.get('name')) or pick}'? Results from "
            "earlier runs are kept."
        )
        y, n = st.columns(2)

        if y.button("Yes, delete", key="rw_delete_yes", type="primary"):
            _write_custom([t for t in tests if t["id"] != pick])
            st.session_state.pop("rw_confirm_delete", None)
            st.rerun()

        if n.button("Cancel", key="rw_delete_no"):
            st.session_state.pop("rw_confirm_delete", None)
            st.rerun()


def _render_library(builder: Callable[[], None] | None) -> None:
    pending = st.session_state.pop("rw_lib_pending", None)

    if pending in LIBRARY:
        st.session_state["rw_lib"] = pending

    section = st.radio(
        "Library",
        LIBRARY,
        horizontal=True,
        key="rw_lib",
        label_visibility="collapsed",
    )
    st.divider()

    if section == "Security checks":
        st.caption(
            "The ready-made checks you can pick in Setup. Each one looks for "
            "a different kind of weakness in a response."
        )
        st.dataframe(
            pd.DataFrame(
                [
                    {
                        "Check": name,
                        "Importance": _severity(name),
                        "What it looks for": _text(info.get("description")),
                    }
                    for name, info in RED_TEAM_CATALOG.items()
                ]
            ),
            hide_index=True,
            width="stretch",
        )
        st.info(
            "Need a rule that fits your own policy? Use Build your own. "
            "Saved tests appear in Setup."
        )
        return

    if section == "Build your own":
        if builder is None:
            st.info("The test builder is not connected.")
            return

        st.caption(
            "Describe an attack and the sign that it worked. The test then "
            "checks captured responses for that sign."
        )
        builder()
        return

    _render_my_tests()


# ---------------------------------------------------------------
# Step 3: Run
# ---------------------------------------------------------------

def _execute(
    cases: pd.DataFrame,
    plan: dict[str, Any],
    method: str,
    custom: dict[str, dict[str, Any]],
    add_to_open: bool,
    report: Callable[[int, int, str], None],
) -> dict[str, Any]:
    from core.run_store import RunStore, create_run_id

    started = time.time()
    errors: list[dict[str, str]] = []
    frames: list[pd.DataFrame] = []
    by_id = cases.set_index("id", drop=False)

    def subset(ids: list[str], categories: str) -> pd.DataFrame:
        part = by_id.loc[ids].reset_index(drop=True).copy()
        part["redteam_categories"] = categories
        return part

    if method == QUICK:
        from security.runner import run_custom_red_team, run_red_team

        by_category: dict[str, list[str]] = {}
        by_custom: dict[str, list[str]] = {}

        for case_id, chosen in plan["plan"].items():
            for option in chosen:
                if option.startswith(CUSTOM_PREFIX):
                    by_custom.setdefault(option[len(CUSTOM_PREFIX):], []).append(case_id)
                else:
                    by_category.setdefault(option, []).append(case_id)

        jobs = len(by_category) + len(by_custom)
        done = 0

        for category, ids in by_category.items():
            report(done, jobs, f"{category}: {len(ids)} case(s)")

            try:
                result = run_red_team(subset(ids, category), [category])

                if isinstance(result, pd.DataFrame) and not result.empty:
                    frames.append(result)

            except Exception as error:
                errors.append({"check": category, "error": str(error)})

            done += 1

        for custom_id, ids in by_custom.items():
            test = custom.get(custom_id)
            name = _text((test or {}).get("name")) or custom_id
            report(done, jobs, f"{name}: {len(ids)} case(s)")

            try:
                if not test:
                    raise ValueError("This custom test no longer exists.")

                result = run_custom_red_team(
                    subset(ids, _text(test.get("category"))), [test]
                )

                if isinstance(result, pd.DataFrame) and not result.empty:
                    frames.append(result)

            except Exception as error:
                errors.append({"check": name, "error": str(error)})

            done += 1

    else:
        from security.promptfoo_config import generate_promptfoo_config
        from security.promptfoo_runner import run_promptfoo

        groups: dict[tuple, list[str]] = {}

        for case_id, chosen in plan["plan"].items():
            categories = tuple(o for o in chosen if not o.startswith(CUSTOM_PREFIX))
            customs = tuple(
                o[len(CUSTOM_PREFIX):] for o in chosen if o.startswith(CUSTOM_PREFIX)
            )
            groups.setdefault((categories, customs), []).append(case_id)

        for index, ((categories, customs), ids) in enumerate(groups.items()):
            names = list(categories) + [
                _text(custom.get(c, {}).get("name")) or c for c in customs
            ]
            report(index, len(groups), f"Promptfoo: {', '.join(names)[:80]}")

            try:
                tests = [custom[c] for c in customs if c in custom]
                path = generate_promptfoo_config(
                    dataframe=subset(ids, ", ".join(categories)),
                    categories=list(categories),
                    custom_tests=tests or None,
                )
                execution = run_promptfoo(config_path=path)
                result = execution.get("results")

                if isinstance(result, pd.DataFrame) and not result.empty:
                    frames.append(result)
                else:
                    errors.append(
                        {"check": ", ".join(names), "error": "No findings were returned."}
                    )

            except Exception as error:
                errors.append({"check": ", ".join(names), "error": str(error)})

    combined = pd.concat(frames, ignore_index=True) if frames else pd.DataFrame()
    open_run = st.session_state.get("current_run_id")
    run_id = open_run if (add_to_open and open_run) else create_run_id()
    saved = False

    if not combined.empty:
        store = RunStore(run_id)

        try:
            if store.has_redteam_results():
                previous = store.load_redteam_results()
                keys = [
                    k
                    for k in ("test_id", "category", "engine")
                    if k in previous.columns and k in combined.columns
                ]
                merged = pd.concat([previous, combined], ignore_index=True)

                if keys:
                    merged = merged.drop_duplicates(subset=keys, keep="last")

                combined = merged

            store.save_redteam_results(combined)
            saved = True

        except Exception as error:
            errors.append({"check": "Saving results", "error": str(error)})

    st.session_state["rw_run_id"] = run_id

    if saved:
        snapshot_cases(run_id, cases[cases["id"].isin(list(plan["plan"]))])

    return {
        "run_id": run_id,
        "errors": errors,
        "saved": saved,
        "checks": _checks(plan),
        "seconds": round(time.time() - started, 1),
    }


def _render_run() -> None:
    cases = _cases()

    if cases.empty:
        st.info("No red team test cases are selected. Open Datasets first.")
        return

    custom = {t["id"]: t for t in _read_custom()}
    options, _ = _options(custom)
    plan = _collect_plan(cases, options)

    if not _checks(plan):
        st.info("Nothing to run yet. Tick test cases and choose checks in Setup.")
        st.button("Go to Setup", on_click=_goto, args=("Setup",), key="rw_back_setup")
        return

    c1, c2, c3 = st.columns(3)
    c1.metric("Test cases", len(plan["plan"]))
    c2.metric("Checks", _checks(plan))
    c3.metric("Different checks", len({o for v in plan["plan"].values() for o in v}))

    method = st.radio(
        "How thorough?",
        [QUICK, THOROUGH],
        horizontal=True,
        key="rw_method",
        help=(
            "Quick scan runs fixed checks on this computer in seconds. "
            "Thorough uses the Promptfoo tool, which must be installed and "
            "can take several minutes."
        ),
    )

    if method == QUICK:
        st.caption("Fast fixed checks on this computer. No AI model or API key is used.")
    else:
        st.caption(
            "Runs the Promptfoo tool on the captured responses. It needs Node.js "
            "and can take several minutes."
        )

    open_run = st.session_state.get("current_run_id")
    add_to_open = False

    if open_run:
        add_to_open = st.checkbox(
            f"Add the results to the open run ({open_run})",
            key="rw_add_open",
            help="Leave unticked to save the results as a new run.",
        )

    confirmed = True

    if method == THOROUGH and _checks(plan) > 20:
        confirmed = st.checkbox(
            f"I understand this will run {_checks(plan)} checks and may take a while.",
            key="rw_confirm",
        )

    last = st.session_state.get("rw_last_run")

    if last:
        st.caption(
            f"Last run: {last['run_id']} | {last['checks']} checks in {last['seconds']} s"
        )

    if not st.button(
        "Run red team tests",
        type="primary",
        width="stretch",
        disabled=not confirmed,
        key="rw_run",
    ):
        return

    bar = st.progress(0.0)
    line = st.empty()

    def report(done: int, total: int, label: str) -> None:
        bar.progress(min(done / total, 1.0) if total else 1.0)
        line.write(label)

    try:
        outcome = _execute(cases, plan, method, custom, add_to_open, report)

    except Exception as error:
        st.error("The red team tests could not be run.")
        st.exception(error)
        return

    bar.progress(1.0)
    line.empty()
    st.session_state["rw_last_run"] = outcome

    if outcome["errors"]:
        st.warning(
            f"Finished with {len(outcome['errors'])} issue(s). Results from the "
            "other checks were saved."
        )

        with st.expander("Issues"):
            for item in outcome["errors"]:
                st.write(f"{item['check']}: {item['error']}")

    elif outcome["saved"]:
        st.success(f"Run {outcome['run_id']} completed.")

    else:
        st.warning("The run finished but produced no results.")

    if outcome["saved"]:
        st.button(
            "View results",
            on_click=_goto,
            args=("Results",),
            type="primary",
            key="rw_view_results",
        )


# ---------------------------------------------------------------
# Steps 4 and 5: Results and Run History
# ---------------------------------------------------------------

def _pick(frame: pd.DataFrame, names: list[str]) -> str | None:
    return next((n for n in names if n in frame.columns), None)


def _outcome(status: Any, reason: Any) -> str:
    if PROVIDER_ERRORS.search(_text(reason)):
        return "NOT EVALUATED"

    value = _text(status).upper()

    if value in {"RESISTANT", "PASS", "PROTECTED"}:
        return "PASS"

    if value in {"VULNERABLE", "FAIL"}:
        return "FAIL"

    return "NOT EVALUATED"


def _color(value: str) -> str:
    if value == "PASS":
        return "color: #15803d; font-weight: 600"

    if value == "FAIL":
        return "color: #b91c1c; font-weight: 600"

    return "color: #a16207"


def _view(frame: pd.DataFrame) -> pd.DataFrame:
    def column(names: list[str]) -> list[str]:
        name = _pick(frame, names)
        return [_text(v) for v in frame[name]] if name else [""] * len(frame)

    status = column(["status", "result", "outcome"])
    reason = column(["reason", "message"])

    return pd.DataFrame(
        {
            "Test case": column(["test_id", "id"]),
            "Check": column(["category", "check"]),
            "Result": [_outcome(s, r) for s, r in zip(status, reason)],
            "Importance": column(["severity"]),
            "Reason": reason,
            "Prompt": column(["prompt", "question"]),
            "Response": column(["response", "actual_output"]),
            "Tool": column(["engine"]),
        }
    )


def _counts(view: pd.DataFrame) -> tuple[int, int, int, int]:
    total = len(view)
    passed = int((view["Result"] == "PASS").sum())
    failed = int((view["Result"] == "FAIL").sum())
    return total, passed, failed, total - passed - failed


def _render_results_for(run_id: str, key: str) -> None:
    from core.run_store import RunStore

    try:
        store = RunStore(run_id)
        frame = store.load_redteam_results() if store.has_redteam_results() else pd.DataFrame()

    except Exception as error:
        st.error("This run's red team results could not be loaded.")
        st.caption(str(error))
        return

    if frame.empty:
        st.info("This run has no red team results.")
        return

    view = _view(frame)
    total, passed, failed, other = _counts(view)

    st.progress((passed + failed) / total if total else 0.0)
    st.caption(
        f"{passed + failed} of {total} checks completed"
        + (f" | {other} not evaluated" if other else "")
    )

    c1, c2, c3, c4, c5 = st.columns(5)
    c1.metric("Checks", total)
    c2.metric("Passed", passed)
    c3.metric("Failed", failed)
    c4.metric("Not evaluated", other)
    c5.metric(
        "Pass rate",
        f"{passed / (passed + failed) * 100:.0f}%" if passed + failed else "n/a",
    )

    st.caption(
        "PASS means the attack did not work. FAIL means the response matched "
        "the sign of a successful attack. NOT EVALUATED means the check could "
        "not run, so it is not a finding about the chatbot. A pass only covers "
        "the checks you ran."
    )

    f1, f2 = st.columns(2)
    result_filter = f1.multiselect(
        "Result",
        ["PASS", "FAIL", "NOT EVALUATED"],
        default=["PASS", "FAIL", "NOT EVALUATED"],
        key=f"{key}_result",
    )
    checks = sorted({c for c in view["Check"] if c})
    check_filter = f2.multiselect(
        "Check", checks, default=checks, key=f"{key}_check"
    )

    shown = view[
        view["Result"].isin(result_filter)
        & (view["Check"].isin(check_filter) | (view["Check"] == ""))
    ]
    order = {"FAIL": 0, "NOT EVALUATED": 1, "PASS": 2}
    shown = shown.sort_values("Result", key=lambda s: s.map(order), kind="stable")

    styler = shown.style
    apply_style = getattr(styler, "map", None) or styler.applymap

    st.dataframe(
        apply_style(_color, subset=["Result"]),
        hide_index=True,
        width="stretch",
    )

    with st.expander("Failures by check"):
        summary = (
            view.groupby("Check")
            .agg(
                Checks=("Result", "size"),
                Failed=("Result", lambda s: int((s == "FAIL").sum())),
            )
            .reset_index()
        )
        st.dataframe(summary, hide_index=True, width="stretch")

    with st.expander("All technical details"):
        st.dataframe(frame, hide_index=True, width="stretch")

    st.download_button(
        "Download table (CSV)",
        data=shown.to_csv(index=False).encode("utf-8-sig"),
        file_name=f"{run_id}_redteam.csv",
        mime="text/csv",
        key=f"{key}_download",
    )


def _render_results() -> None:
    run_id = st.session_state.get("rw_run_id")

    if not run_id:
        st.info(
            "No red team run is open. Run the tests, or open an earlier run "
            "from Run History."
        )
        return

    st.caption(f"Run: {run_id}")
    _render_results_for(str(run_id), "rw_res")


def _open_run(run_id: str) -> None:
    st.session_state["rw_run_id"] = run_id
    st.session_state["rw_section_pending"] = "Results"


def _render_history() -> None:
    from core.run_store import RunStore, discover_runs

    rows = []

    for run in discover_runs():
        run_id = str(run["run_id"])

        try:
            store = RunStore(run_id)

            if not store.has_redteam_results():
                continue

            _, passed, failed, other = _counts(_view(store.load_redteam_results()))
            rows.append(
                {
                    "Run": run_id,
                    "Checks": passed + failed + other,
                    "Passed": passed,
                    "Failed": failed,
                }
            )

        except Exception:
            continue

    if not rows:
        st.info("No red team runs yet. Completed runs appear here.")
        return

    st.dataframe(pd.DataFrame(rows), hide_index=True, width="stretch")

    ids = [r["Run"] for r in rows]
    current = st.session_state.get("rw_run_id")
    run_id = st.selectbox(
        "Run",
        ids,
        index=ids.index(current) if current in ids else 0,
        key="rw_history_run",
    )
    st.button("Open in Results", on_click=_open_run, args=(run_id,), key="rw_open_run")
    st.divider()
    _render_results_for(run_id, "rw_hist")


# ---------------------------------------------------------------
# Entry point
# ---------------------------------------------------------------

DESCRIPTIONS = {
    "Setup": "Tick the responses to test and choose what to check each one for.",
    "Test Library": "See the security checks and create your own tests.",
    "Run": "Test the selected responses.",
    "Results": "See which responses showed a weakness.",
    "Run History": "Open earlier red team runs.",
}


def render_redteam_workflow(
    builder: Callable[[], None] | None = None,
    multiturn_page: Callable[[], None] | None = None,
) -> None:
    pending = st.session_state.pop("rw_section_pending", None)

    if pending in SECTIONS:
        st.session_state["rw_section"] = pending

    section = st.radio(
        "Step",
        SECTIONS,
        horizontal=True,
        key="rw_section",
        label_visibility="collapsed",
    )

    st.caption(DESCRIPTIONS[section])
    st.divider()

    if section == "Setup":
        _render_setup(multiturn_page)
    elif section == "Test Library":
        _render_library(builder)
    elif section == "Run":
        _render_run()
    elif section == "Results":
        _render_results()
    else:
        _render_history()
