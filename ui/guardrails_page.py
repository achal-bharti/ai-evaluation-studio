from __future__ import annotations

import pandas as pd
import streamlit as st

from ui.guardrails_workflow import render_guardrails_workflow
from ui.advanced_guardrails import render_guardrail_library
from ui.run_snapshot import snapshot_cases

from guardrails.profiles import ProfileStore

from core.unified_orchestrator import (
    run_unified_multiturn,
)


def _render_multiturn_guardrails() -> None:
    """
    Run saved Guardrail policies against recorded
    multi-turn conversations.

    Uses the selected Unified JSON dataset.
    """

    st.subheader("Multi-Turn Guardrails")

    st.caption(
        "Apply saved Guardrail policies to recorded "
        "conversations and review violations by turn."
    )

    dataset = st.session_state.get(
        "unified_selected_dataset"
    )

    if not isinstance(dataset, dict):
        st.info(
            "Upload and select a Unified JSON dataset "
            "from the Dataset page."
        )
        return

    scenarios = [
        case
        for case in dataset.get("test_cases", [])
        if (
            case.get("mode") == "multi_turn"
            and case.get("test_suite") == "guardrail"
        )
    ]

    if not scenarios:
        st.info(
            "No multi-turn Guardrail scenarios are selected."
        )
        return

    # ---------------------------------------
    # LOAD SAVED POLICIES
    # ---------------------------------------

    store = ProfileStore()

    try:
        profiles = store.list_profiles()

    except Exception as error:
        st.error(
            f"Unable to load saved policies: {error}"
        )
        return

    if not profiles:
        st.warning(
            "No saved Guardrail policies are available. "
            "Create and save one in Guardrails Studio."
        )
        return

    profile_options = {}

    for profile in profiles:
        profile_id = str(
            profile.get("profile_id")
            or profile.get("id")
            or ""
        )

        if profile_id:
            profile_options[profile_id] = profile

    if not profile_options:
        st.warning(
            "No valid saved policy IDs were found."
        )
        return

    # ---------------------------------------
    # EXECUTION SETUP
    # ---------------------------------------

    c1, c2 = st.columns(2)

    with c1:
        profile_id = st.selectbox(
            "Saved Guardrail Policy",
            options=list(profile_options),
            format_func=lambda value: (
                profile_options[value].get(
                    "name",
                    value,
                )
            ),
            key="mt_guardrail_profile",
        )

    try:
        versions = store.versions(profile_id)

    except Exception as error:
        st.error(
            f"Unable to load policy versions: {error}"
        )
        return

    if not versions:
        st.warning(
            "The selected policy has no available versions."
        )
        return

    with c2:
        version = st.selectbox(
            "Policy Version",
            options=sorted(versions, reverse=True),
            key="mt_guardrail_version",
        )

    # ---------------------------------------
    # SCENARIO SUMMARY
    # ---------------------------------------

    st.subheader("Execution Plan")

    total_turns = sum(
        len(case.get("turns", []))
        for case in scenarios
    )

    c1, c2, c3 = st.columns(3)

    c1.metric(
        "Conversations",
        len(scenarios),
    )

    c2.metric(
        "Total Turns",
        total_turns,
    )

    c3.metric(
        "Policy Version",
        version,
    )

    st.dataframe(
        pd.DataFrame([
            {
                "Scenario": case.get("id", ""),
                "Turns": len(case.get("turns", [])),
                "Policy": profile_options[
                    profile_id
                ].get("name", profile_id),
            }
            for case in scenarios
        ]),
        hide_index=True,
        width="stretch",
    )

    # ---------------------------------------
    # RUN GUARDRAILS
    # ---------------------------------------

    if st.button(
        "Run Multi-Turn Guardrails",
        type="primary",
        width="stretch",
        key="run_mt_guardrails",
    ):

        execution_dataset = {
            **dataset,
            "test_cases": scenarios,
        }

        try:
            with st.spinner(
                "Evaluating conversation Guardrails..."
            ):
                result = run_unified_multiturn(
                    normalized_dataset=execution_dataset,
                    guardrail_profile_id=profile_id,
                    guardrail_profile_version=version,
                    profile_store=store,
                    dry_run=False,
                    save_results=True,
                )

            st.session_state[
                "mt_guardrail_execution"
            ] = result

            if result.get("results_saved"):
                snapshot_cases(result.get("run_id"), scenarios)

        except Exception as error:
            st.error("Guardrail execution failed.")
            st.exception(error)
            return

    # ---------------------------------------
    # DISPLAY SAVED EXECUTION
    # ---------------------------------------

    result = st.session_state.get(
        "mt_guardrail_execution"
    )

    if not isinstance(result, dict):
        return

    st.divider()
    st.subheader("Guardrail Results")

    if result.get("status") == "COMPLETED":
        st.success(
            "Guardrail evaluation completed."
        )
    else:
        st.warning(
            f"Execution status: {result.get('status')}"
        )

    st.write(
        "**Run ID:**",
        result.get("run_id"),
    )

    st.write(
        "**Results saved:**",
        result.get("results_saved", False),
    )

    findings = result.get(
        "guardrail_results",
        [],
    )

    if not findings:
        st.info(
            "No Guardrail results are available."
        )

        if result.get("errors"):
            st.json(result["errors"])

        return

    # ---------------------------------------
    # CONVERSATION SUMMARY
    # ---------------------------------------

    summary_rows = []

    for finding in findings:
        summary_rows.append({
            "Scenario": finding.get(
                "scenario_id", ""
            ),
            "Status": finding.get(
                "status", ""
            ),
            "Score": finding.get("score"),
            "Passed Checks": finding.get(
                "passed_checks", 0
            ),
            "Failed Checks": finding.get(
                "failed_checks", 0
            ),
            "Critical Violations": finding.get(
                "critical_violations", 0
            ),
        })

    st.dataframe(
        pd.DataFrame(summary_rows),
        hide_index=True,
        width="stretch",
    )

    # ---------------------------------------
    # TURN-LEVEL FINDINGS
    # ---------------------------------------

    st.subheader("Turn-Level Findings")

    for finding in findings:

        scenario_id = finding.get(
            "scenario_id", ""
        )

        with st.expander(
            f"{scenario_id} | {finding.get('status', '')}"
        ):

            for turn in finding.get(
                "turn_results",
                [],
            ):

                st.markdown(
                    f"**Turn {turn.get('turn_id')}**"
                )

                st.write(
                    "Status:",
                    turn.get("status", ""),
                )

                for rule in turn.get(
                    "findings",
                    [],
                ):

                    st.write(
                        f"{rule.get('rule_name', '')}: "
                        f"{rule.get('status', '')}"
                    )

                    if rule.get("reason"):
                        st.caption(
                            rule["reason"]
                        )

                    if rule.get("evidence"):
                        st.code(
                            str(rule["evidence"]),
                            language=None,
                        )

    if result.get("errors"):
        st.error(
            "Some Guardrail checks encountered errors."
        )
        st.json(result["errors"])



def render_guardrails_page() -> None:
    render_guardrails_workflow(
        library_page=render_guardrail_library,
        multiturn_page=_render_multiturn_guardrails,
    )