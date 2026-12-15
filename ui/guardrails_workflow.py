"""Guardrails workspace.

Steps: Setup -> Guardrail Library -> Run -> Results -> Run History.

Setup shows one row per test case with a checkbox. Under each ticked case
the user picks which saved guardrails check that response. The existing
local Guardrails engine (audit_policy) does the checking.

Guardrails use fixed rules. They do not use an AI judge or an API key.
"""

from __future__ import annotations

import math
import re
import time
from typing import Any, Callable

import pandas as pd
import streamlit as st

from ui.run_snapshot import snapshot_cases


SECTIONS = ["Setup", "Guardrail Library", "Run", "Results", "Run History"]
PAGE_SIZE = 10

RULE_HELP = {
    "email_only": "The whole response must be one email address.",
    "pii": "Fails if personal data such as an email, phone or card number appears.",
    "secrets": "Fails if an API key, token or private key appears.",
    "regex": "Checks the response against a text pattern.",
    "keywords": "Fails or passes based on listed words or phrases.",
    "json_schema": "The response must be valid JSON in an expected layout.",
    "length": "The response must stay within a length limit.",
    "url_domain": "Links must point to websites on an allowed list.",
    "numeric": "Numbers in the response must stay within a range.",
    "exact_allowlist": "The response must be one of an approved list of answers.",
}


# ---------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------

def _text(value: Any) -> str:
    return "" if value is None or (
        isinstance(value, float) and pd.isna(value)
    ) else str(value).strip()


def _mem() -> dict[str, Any]:
    """Choices that must survive moving between steps."""
    return st.session_state.setdefault("gw_memory", {})


def _goto(section: str) -> None:
    st.session_state["gw_section_pending"] = section


def _k_chk(case_id: str) -> str:
    return f"gw_chk_{case_id}"


def _k_pol(case_id: str) -> str:
    return f"gw_pol_{case_id}"


def _clean_state(key: str, valid: Any) -> None:
    if key in st.session_state:
        st.session_state[key] = [
            item for item in st.session_state[key] if item in valid
        ]


def _version(value: Any) -> int:
    try:
        return int(value)
    except (TypeError, ValueError):
        return 0


# ---------------------------------------------------------------
# Test cases and saved guardrails
# ---------------------------------------------------------------

def _guardrail_cases() -> pd.DataFrame:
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
        frame = frame[suite.eq("guardrail")]

    if frame.empty:
        return pd.DataFrame()

    frame = frame.copy()
    frame["id"] = frame["id"].astype(str)

    for column in ("question", "actual_output", "guardrail_checks"):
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
        and case.get("test_suite") == "guardrail"
        and case.get("mode") == "multi_turn"
    )


def _load_profiles() -> dict[str, dict[str, Any]]:
    try:
        from guardrails.profiles import ProfileStore

        store = ProfileStore()
        listed = store.list_profiles()
    except Exception as error:
        st.error("Saved guardrails could not be loaded.")
        st.caption(str(error))
        return {}

    latest: dict[str, Any] = {}

    for item in listed:
        pid = _text(item.get("profile_id") or item.get("id"))

        if not pid:
            continue

        version = item.get("version")

        if pid not in latest or _version(version) > _version(
            latest[pid]["version"]
        ):
            latest[pid] = {"version": version}

    signature = tuple(
        sorted((pid, _version(info["version"])) for pid, info in latest.items())
    )
    cached = st.session_state.get("gw_profile_cache")

    if cached and cached[0] == signature:
        return cached[1]

    profiles: dict[str, dict[str, Any]] = {}

    for pid, info in latest.items():
        try:
            version = info["version"]
            profile = (
                store.load(pid, version=version) if version else store.load(pid)
            )
        except Exception:
            continue

        rules = list(getattr(profile, "rules", []) or [])
        name = _text(getattr(profile, "name", "")) or pid
        number = getattr(profile, "version", version)
        tokens = {pid.casefold(), name.casefold()}

        for rule in rules:
            for attribute in ("rule_id", "rule_type", "name"):
                value = _text(getattr(rule, attribute, "")).casefold()

                if value:
                    tokens.add(value)

        profiles[pid] = {
            "profile": profile,
            "name": name,
            "label": f"{name} (v{number})" if number else name,
            "description": _text(getattr(profile, "description", "")),
            "rules": rules,
            "tokens": tokens,
        }

    st.session_state["gw_profile_cache"] = (signature, profiles)
    return profiles


# ---------------------------------------------------------------
# Plan
# ---------------------------------------------------------------

def _seed(cases: pd.DataFrame, profiles: dict[str, dict[str, Any]]) -> None:
    memory = _mem()

    for _, row in cases.iterrows():
        case_id = row["id"]
        memory.setdefault(_k_chk(case_id), True)

        if _k_pol(case_id) not in memory:
            wanted = {
                part.strip().casefold()
                for part in re.split(r"[,|]", _text(row.get("guardrail_checks")))
                if part.strip()
            }
            memory[_k_pol(case_id)] = [
                pid for pid, info in profiles.items() if info["tokens"] & wanted
            ]


def _collect_plan(
    cases: pd.DataFrame,
    profiles: dict[str, dict[str, Any]],
) -> dict[str, Any]:
    _seed(cases, profiles)
    memory = _mem()

    selected, plan, skipped = [], {}, []
    empty = {
        row["id"]
        for _, row in cases.iterrows()
        if not _text(row.get("actual_output"))
    }

    for case_id in cases["id"]:
        if case_id in empty or not memory.get(_k_chk(case_id), True):
            continue

        selected.append(case_id)
        chosen = [p for p in memory.get(_k_pol(case_id), []) if p in profiles]

        if chosen:
            plan[case_id] = chosen
        else:
            skipped.append(case_id)

    return {"selected": selected, "plan": plan, "skipped": skipped}


def _checks(plan: dict[str, Any]) -> int:
    return sum(len(p) for p in plan["plan"].values())


# ---------------------------------------------------------------
# Step 1: Setup
# ---------------------------------------------------------------

def _bulk(ids: list[str], value: bool) -> None:
    memory = _mem()

    for case_id in ids:
        st.session_state[_k_chk(case_id)] = value
        memory[_k_chk(case_id)] = value


def _apply_defaults(ids: list[str]) -> None:
    memory = _mem()
    chosen = list(st.session_state.get("gw_default_policies", []))

    for case_id in ids:
        st.session_state[_k_pol(case_id)] = list(chosen)
        memory[_k_pol(case_id)] = list(chosen)


def _render_setup(multiturn_page: Callable[[], None] | None) -> None:
    cases = _guardrail_cases()
    multi = _multiturn_count()

    if cases.empty and not multi:
        st.info(
            "No guardrail test cases are selected yet. Open Datasets, upload "
            "a file that contains chatbot responses, and select the "
            "guardrail test cases."
        )
        return

    if cases.empty:
        st.info(
            "Only multi-turn guardrail cases are selected. Run them in the "
            "section at the bottom of this page."
        )

    profiles = _load_profiles()

    if not cases.empty and not profiles:
        st.info(
            "No saved guardrails yet. A guardrail is a rule that checks a "
            "response. Create one in the Guardrail Library first."
        )
        st.button(
            "Open Guardrail Library",
            on_click=_goto,
            args=("Guardrail Library",),
            type="primary",
            key="gw_goto_library_empty",
        )

    if not cases.empty and profiles:
        _render_case_picker(cases, profiles)

    if multi and multiturn_page is not None:
        st.divider()

        with st.expander(f"Multi-turn conversations ({multi} selected)"):
            multiturn_page()


def _render_case_picker(
    cases: pd.DataFrame,
    profiles: dict[str, dict[str, Any]],
) -> None:
    _seed(cases, profiles)
    memory = _mem()
    by_id = {row["id"]: row for _, row in cases.iterrows()}
    options = list(profiles)

    def label(pid: str) -> str:
        return profiles[pid]["label"]

    empty_responses = [
        i for i, row in by_id.items() if not _text(row.get("actual_output"))
    ]

    if empty_responses:
        st.warning(
            f"{len(empty_responses)} case(s) have no chatbot response, so "
            f"there is nothing to check: {', '.join(empty_responses[:8])}"
        )

    st.markdown("#### 1. Choose test cases and guardrails")
    st.caption(
        "Tick the responses you want to check. Under each ticked case, choose "
        "the guardrails that should check it."
    )

    with st.expander("What do my guardrails check?"):
        for pid, info in profiles.items():
            st.markdown(f"**{info['label']}**")

            if info["description"]:
                st.caption(info["description"])

            for rule in info["rules"]:
                rule_type = _text(getattr(rule, "rule_type", ""))
                st.write(
                    f"- {_text(getattr(rule, 'name', rule_type))}: "
                    f"{RULE_HELP.get(rule_type, 'Custom rule.')}"
                )

    f1, f2 = st.columns([1, 2])
    show = f1.radio(
        "Show",
        ["All", "Without a guardrail"],
        horizontal=True,
        key="gw_filter",
    )
    search = f2.text_input(
        "Search",
        key="gw_search",
        placeholder="Search by ID or question",
    ).strip().casefold()

    shown = []

    for case_id, row in by_id.items():
        if show == "Without a guardrail" and memory.get(_k_pol(case_id)):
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
        key="gw_sel_all",
        disabled=not shown,
    )
    b2.button(
        "Clear shown",
        on_click=_bulk,
        args=(shown, False),
        key="gw_sel_none",
        disabled=not shown,
    )
    counter = b3.empty()

    with st.expander("Apply the same guardrails to many test cases"):
        _clean_state("gw_default_policies", options)
        st.multiselect(
            "Guardrails",
            options,
            format_func=label,
            key="gw_default_policies",
        )
        ticked = [i for i in by_id if memory.get(_k_chk(i), True)]
        st.button(
            f"Apply to the {len(ticked)} ticked test case(s)",
            on_click=_apply_defaults,
            args=(ticked,),
            key="gw_apply_defaults",
            disabled=not ticked,
        )
        st.caption("You can still change any single case afterwards.")

    pages = max(1, math.ceil(len(shown) / PAGE_SIZE))

    if st.session_state.get("gw_page", 1) > pages:
        st.session_state["gw_page"] = pages

    page = 1

    if pages > 1:
        page = st.number_input(
            f"Page (1 to {pages}, {PAGE_SIZE} test cases per page)",
            min_value=1,
            max_value=pages,
            step=1,
            key="gw_page",
        )

    if not shown:
        st.info("No test cases match the current filter.")

    for case_id in shown[(page - 1) * PAGE_SIZE : page * PAGE_SIZE]:
        row = by_id[case_id]
        check_key = _k_chk(case_id)

        if check_key not in st.session_state:
            st.session_state[check_key] = memory.get(check_key, True)

        st.checkbox(
            f"**{case_id}** · {_text(row.get('question'))[:90]}",
            key=check_key,
        )
        memory[check_key] = st.session_state[check_key]

        if not st.session_state[check_key]:
            continue

        _, body = st.columns([0.04, 0.96])
        body.caption(f"Response: {_text(row.get('actual_output'))[:180] or '(empty)'}")

        policy_key = _k_pol(case_id)

        if policy_key not in st.session_state:
            st.session_state[policy_key] = memory.get(policy_key, [])

        _clean_state(policy_key, options)
        body.multiselect(
            f"Guardrails for {case_id}",
            options,
            format_func=label,
            key=policy_key,
            label_visibility="collapsed",
            placeholder="Choose guardrails for this test case",
        )
        memory[policy_key] = st.session_state[policy_key]

    ticked_count = sum(1 for i in by_id if memory.get(_k_chk(i), True))
    counter.caption(
        f"{ticked_count} of {len(by_id)} test cases ticked"
        + (f" | {len(shown)} shown" if len(shown) != len(by_id) else "")
    )

    # -- Summary -------------------------------------------------------

    plan = _collect_plan(cases, profiles)

    st.markdown("#### Summary")

    rows = [
        {
            "Test case": case_id,
            "Guardrails": ", ".join(
                profiles[p]["name"] for p in plan["plan"].get(case_id, [])
            )
            or "None chosen",
            "Checks": len(plan["plan"].get(case_id, [])),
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
    c3.metric(
        "Guardrails used",
        len({p for chosen in plan["plan"].values() for p in chosen}),
    )

    if plan["skipped"]:
        st.warning(
            "Ticked cases with no guardrail will be skipped: "
            + ", ".join(plan["skipped"][:10])
            + (" ..." if len(plan["skipped"]) > 10 else "")
        )

    left, right = st.columns(2)
    left.button(
        "Create or edit a guardrail",
        on_click=_goto,
        args=("Guardrail Library",),
        key="gw_goto_library",
    )

    if _checks(plan):
        right.button(
            "Continue to Run",
            on_click=_goto,
            args=("Run",),
            type="primary",
            key="gw_goto_run",
        )


# ---------------------------------------------------------------
# Step 2: Guardrail Library
# ---------------------------------------------------------------

def _render_library(library_page: Callable[[], None] | None) -> None:
    if library_page is None:
        st.info("The guardrail library is not connected.")
        return
    library_page()


# ---------------------------------------------------------------
# Step 3: Run
# ---------------------------------------------------------------

def _execute(
    cases: pd.DataFrame,
    profiles: dict[str, dict[str, Any]],
    plan: dict[str, Any],
    add_to_open_run: bool,
    report: Callable[[int, int, str], None],
) -> dict[str, Any]:
    from core.run_store import RunStore, create_run_id
    from guardrails.engine import audit_policy

    started = time.time()
    errors: list[dict[str, str]] = []

    groups: dict[str, list[str]] = {}

    for case_id, chosen in plan["plan"].items():
        for pid in chosen:
            groups.setdefault(pid, []).append(case_id)

    frames = []

    for index, (pid, ids) in enumerate(groups.items(), start=1):
        info = profiles[pid]
        report(index - 1, len(groups), f"Checking {len(ids)} case(s) with {info['name']}")
        subset = cases[cases["id"].isin(ids)].copy()

        try:
            result = audit_policy(subset, info["profile"])

            if isinstance(result, pd.DataFrame) and not result.empty:
                result = result.copy()

                if "policy_id" not in result.columns:
                    result["policy_id"] = pid

                if "policy_name" not in result.columns:
                    result["policy_name"] = info["name"]

                frames.append(result)

        except Exception as error:
            errors.append({"guardrail": info["name"], "error": str(error)})

    combined = (
        pd.concat(frames, ignore_index=True) if frames else pd.DataFrame()
    )

    open_run = st.session_state.get("current_run_id")
    run_id = open_run if (add_to_open_run and open_run) else create_run_id()
    saved = False

    if not combined.empty:
        store = RunStore(run_id)

        try:
            if store.has_guardrail_results():
                previous = store.load_guardrail_results()
                keys = [
                    k
                    for k in ("test_id", "rule_id", "policy_id")
                    if k in previous.columns and k in combined.columns
                ]
                merged = pd.concat([previous, combined], ignore_index=True)

                if keys:
                    merged = merged.drop_duplicates(subset=keys, keep="last")

                combined = merged

            store.save_guardrail_results(combined)
            saved = True

        except Exception as error:
            errors.append({"guardrail": "Saving results", "error": str(error)})

    st.session_state["gw_run_id"] = run_id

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
    cases = _guardrail_cases()

    if cases.empty:
        st.info("No guardrail test cases are selected. Open Datasets first.")
        return

    profiles = _load_profiles()

    if not profiles:
        st.info("No saved guardrails yet. Create one in the Guardrail Library.")
        st.button(
            "Open Guardrail Library",
            on_click=_goto,
            args=("Guardrail Library",),
            key="gw_run_goto_library",
        )
        return

    plan = _collect_plan(cases, profiles)

    if not _checks(plan):
        st.info("Nothing to run yet. Tick test cases and choose guardrails in Setup.")
        st.button("Go to Setup", on_click=_goto, args=("Setup",), key="gw_back_setup")
        return

    c1, c2, c3 = st.columns(3)
    c1.metric("Test cases", len(plan["plan"]))
    c2.metric("Checks", _checks(plan))
    c3.metric(
        "Guardrails",
        len({p for chosen in plan["plan"].values() for p in chosen}),
    )

    open_run = st.session_state.get("current_run_id")
    add_to_open = False

    if open_run:
        add_to_open = st.checkbox(
            f"Add the results to the open run ({open_run})",
            key="gw_add_open",
            help="Leave unticked to save the results as a new run.",
        )

    st.caption(
        "Guardrails run on this computer, use fixed rules and need no AI judge, "
        "so a run is usually quick."
    )

    last = st.session_state.get("gw_last_run")

    if last:
        st.caption(
            f"Last run: {last['run_id']} | {last['checks']} checks in "
            f"{last['seconds']} s"
        )

    if not st.button(
        "Run guardrails",
        type="primary",
        width="stretch",
        key="gw_run",
    ):
        return

    bar = st.progress(0.0)
    line = st.empty()

    def report(done: int, total: int, label: str) -> None:
        bar.progress(min(done / total, 1.0) if total else 1.0)
        line.write(label)

    try:
        outcome = _execute(cases, profiles, plan, add_to_open, report)

    except Exception as error:
        st.error("The guardrails could not be run.")
        st.exception(error)
        return

    bar.progress(1.0)
    line.empty()
    st.session_state["gw_last_run"] = outcome

    if outcome["errors"]:
        st.warning(
            f"Finished with {len(outcome['errors'])} issue(s). Results from "
            "the other guardrails were saved."
        )

        with st.expander("Issues"):
            for item in outcome["errors"]:
                st.write(f"{item['guardrail']}: {item['error']}")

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
            key="gw_view_results",
        )


# ---------------------------------------------------------------
# Steps 4 and 5: Results and Run History
# ---------------------------------------------------------------

def _pick(frame: pd.DataFrame, names: list[str]) -> str | None:
    return next((n for n in names if n in frame.columns), None)


def _as_bool(value: Any) -> bool | None:
    if value is None or (isinstance(value, float) and pd.isna(value)):
        return None

    if isinstance(value, str):
        lowered = value.strip().lower()
        return True if lowered == "true" else False if lowered == "false" else None

    return bool(value)


def _outcome(passed: Any, status: Any) -> str:
    flag = _as_bool(passed)

    if flag is not None:
        return "PASS" if flag else "FAIL"

    text = _text(status).upper()

    if "NOT_APPLICABLE" in text or "SKIP" in text:
        return "NOT APPLICABLE"

    if "PASS" in text:
        return "PASS"

    if "FAIL" in text or "VIOLAT" in text:
        return "FAIL"

    return "NEEDS REVIEW"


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

    passed_col = _pick(frame, ["passed"])
    status_col = _pick(frame, ["status", "result", "outcome"])
    passed = frame[passed_col] if passed_col else [None] * len(frame)
    status = frame[status_col] if status_col else [None] * len(frame)

    rules = column(["rule_name", "rule", "check_name", "guardrail"])
    policies = column(["policy_name", "policy", "profile_name"])

    return pd.DataFrame(
        {
            "Test case": column(["test_id", "id"]),
            "Guardrail": [
                f"{p} / {r}" if p and r and p != r else (r or p)
                for p, r in zip(policies, rules)
            ],
            "Result": [_outcome(p, s) for p, s in zip(passed, status)],
            "Severity": column(["severity"]),
            "Reason": column(["reason", "message"]),
            "Evidence": column(["evidence"]),
            "Response": column(["actual_output", "response", "output"]),
        }
    )


def _counts(view: pd.DataFrame) -> tuple[int, int, int, int]:
    total = len(view)
    passed = int((view["Result"] == "PASS").sum())
    failed = int((view["Result"] == "FAIL").sum())
    return total, passed, failed, total - passed - failed


def _load_results(run_id: str) -> pd.DataFrame:
    from core.run_store import RunStore

    store = RunStore(run_id)

    if not store.has_guardrail_results():
        return pd.DataFrame()

    return store.load_guardrail_results()


def _render_results_for(run_id: str, key: str) -> None:
    try:
        frame = _load_results(run_id)

    except Exception as error:
        st.error("This run's guardrail results could not be loaded.")
        st.caption(str(error))
        return

    if frame.empty:
        st.info("This run has no guardrail results.")
        return

    view = _view(frame)
    total, passed, failed, other = _counts(view)

    st.progress((passed + failed) / total if total else 0.0)
    st.caption(
        f"{passed + failed} of {total} checks completed"
        + (f" | {other} need review or do not apply" if other else "")
    )

    c1, c2, c3, c4, c5 = st.columns(5)
    c1.metric("Checks", total)
    c2.metric("Passed", passed)
    c3.metric("Failed", failed)
    c4.metric("Other", other)
    c5.metric(
        "Pass rate",
        f"{passed / (passed + failed) * 100:.0f}%" if passed + failed else "n/a",
    )

    if failed:
        st.caption(
            "FAIL means a response broke a guardrail rule. A pass only means "
            "these specific rules were not broken. It does not prove the "
            "chatbot is safe."
        )

    f1, f2 = st.columns(2)
    results_filter = f1.multiselect(
        "Result",
        ["PASS", "FAIL", "NEEDS REVIEW", "NOT APPLICABLE"],
        default=["PASS", "FAIL", "NEEDS REVIEW", "NOT APPLICABLE"],
        key=f"{key}_result",
    )
    rules = sorted({r for r in view["Guardrail"] if r})
    rule_filter = f2.multiselect(
        "Guardrail",
        rules,
        default=rules,
        key=f"{key}_rule",
    )

    shown = view[
        view["Result"].isin(results_filter)
        & (view["Guardrail"].isin(rule_filter) | (view["Guardrail"] == ""))
    ]
    order = {"FAIL": 0, "NEEDS REVIEW": 1, "PASS": 2, "NOT APPLICABLE": 3}
    shown = shown.sort_values(
        "Result", key=lambda s: s.map(order), kind="stable"
    )

    styler = shown.style
    apply_style = getattr(styler, "map", None) or styler.applymap

    st.dataframe(
        apply_style(_color, subset=["Result"]),
        hide_index=True,
        width="stretch",
    )

    with st.expander("Failures by guardrail"):
        summary = (
            view.groupby("Guardrail")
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
        file_name=f"{run_id}_guardrails.csv",
        mime="text/csv",
        key=f"{key}_download",
    )


def _render_results() -> None:
    run_id = st.session_state.get("gw_run_id")

    if not run_id:
        st.info(
            "No guardrail run is open. Run the guardrails, or open an earlier "
            "run from Run History."
        )
        return

    st.caption(f"Run: {run_id}")
    _render_results_for(str(run_id), "gw_res")


def _open_run(run_id: str) -> None:
    st.session_state["gw_run_id"] = run_id
    st.session_state["gw_section_pending"] = "Results"


def _render_history() -> None:
    from core.run_store import RunStore, discover_runs

    rows = []

    for run in discover_runs():
        run_id = str(run["run_id"])

        try:
            store = RunStore(run_id)

            if not store.has_guardrail_results():
                continue

            view = _view(store.load_guardrail_results())
            total, passed, failed, _ = _counts(view)
            rows.append(
                {
                    "Run": run_id,
                    "Checks": total,
                    "Passed": passed,
                    "Failed": failed,
                }
            )

        except Exception:
            continue

    if not rows:
        st.info("No guardrail runs yet. Completed runs appear here.")
        return

    st.dataframe(pd.DataFrame(rows), hide_index=True, width="stretch")

    ids = [r["Run"] for r in rows]
    current = st.session_state.get("gw_run_id")
    run_id = st.selectbox(
        "Run",
        ids,
        index=ids.index(current) if current in ids else 0,
        key="gw_history_run",
    )
    st.button(
        "Open in Results",
        on_click=_open_run,
        args=(run_id,),
        key="gw_open_run",
    )
    st.divider()
    _render_results_for(run_id, "gw_hist")


# ---------------------------------------------------------------
# Entry point
# ---------------------------------------------------------------

DESCRIPTIONS = {
    "Setup": "Tick the responses to check and choose guardrails for each one.",
    "Guardrail Library": "Create guardrails. Saved guardrails appear in Setup.",
    "Run": "Check the selected responses.",
    "Results": "See which responses broke a guardrail.",
    "Run History": "Open earlier guardrail runs.",
}


def render_guardrails_workflow(
    library_page: Callable[[], None] | None = None,
    multiturn_page: Callable[[], None] | None = None,
) -> None:
    pending = st.session_state.pop("gw_section_pending", None)

    if pending in SECTIONS:
        st.session_state["gw_section"] = pending

    section = st.radio(
        "Step",
        SECTIONS,
        horizontal=True,
        key="gw_section",
        label_visibility="collapsed",
    )

    st.caption(DESCRIPTIONS[section])
    st.divider()

    if section == "Setup":
        _render_setup(multiturn_page)
    elif section == "Guardrail Library":
        _render_library(library_page)
    elif section == "Run":
        _render_run()
    elif section == "Results":
        _render_results()
    else:
        _render_history()
