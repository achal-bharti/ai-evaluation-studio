"""Reports & Export.

Pick a finished run, review it, and download one detailed report that
covers quality, guardrails and red teaming. The original DeepEval
reports stay available for runs that have standard results.
"""

from __future__ import annotations

from typing import Any

import pandas as pd
import streamlit as st

from reports.unified_report import (
    build_excel,
    findings_table,
    generate_unified_html,
    load_run_report_data,
    lookup_from_frame,
    lookup_from_unified,
    summarize,
)


CLASSIC_KEY = "rp_classic"
PREVIEW_HEIGHT = 900


# ---------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------

def _runs() -> list[str]:
    try:
        from core.run_store import discover_runs

        return [str(run["run_id"]) for run in discover_runs()]

    except Exception as error:
        st.error("Earlier runs could not be listed.")
        st.caption(str(error))
        return []


def _default_run(runs: list[str]) -> int:
    for key in ("current_run_id", "gw_run_id", "rw_run_id"):
        value = st.session_state.get(key)

        if value in runs:
            return runs.index(value)

    return 0


def _case_lookup() -> dict[str, dict[str, Any]]:
    """Prompts and conversations currently loaded in the Studio."""
    lookup: dict[str, dict[str, Any]] = {}

    csv_rows = st.session_state.get("dataset")

    if isinstance(csv_rows, pd.DataFrame):
        lookup.update(lookup_from_frame(csv_rows))

    for key in ("unified_dataset", "unified_selected_dataset"):
        dataset = st.session_state.get(key)

        if isinstance(dataset, dict):
            lookup.update(lookup_from_unified(dataset))

    return lookup


def _preview(report_html: str) -> None:
    """Show the report with working filters and tooltips.

    Every value in the report is escaped when it is built, so dataset and
    chatbot text cannot run as script. Newer Streamlit versions use
    st.iframe; older ones use the original component.
    """
    if hasattr(st, "iframe"):
        st.iframe(report_html, height=PREVIEW_HEIGHT)
        return

    import streamlit.components.v1 as components

    components.html(report_html, height=PREVIEW_HEIGHT, scrolling=True)


def _download(label: str, data: Any, name: str, mime: str, key: str, primary: bool = False) -> None:
    if data is None:
        st.button(label, disabled=True, width="stretch", key=key)
        return

    st.download_button(
        label,
        data=data,
        file_name=name,
        mime=mime,
        type="primary" if primary else "secondary",
        width="stretch",
        key=key,
    )


# ---------------------------------------------------------------
# Classic DeepEval reports (unchanged generators)
# ---------------------------------------------------------------

def _build_classic(store: Any, run_id: str, results: pd.DataFrame) -> dict[str, Any]:
    from reports.csv_export import generate_csv
    from reports.excel_export import generate_excel_report
    from reports.html_report import generate_html_report
    from reports.pdf_report import generate_pdf_report
    from ui.state import load_optional_run_result, supported_call

    base = {
        "aggregated_results": results,
        "raw_results": store.load_raw_results(),
        "config": store.load_config(),
        "run_id": run_id,
    }
    optional = {
        "guardrail_results": load_optional_run_result(
            store, "guardrail_results", "load_guardrail_results"
        ),
        "redteam_results": load_optional_run_result(
            store, "redteam_results", "load_redteam_results"
        ),
    }

    return {
        "run_id": run_id,
        "csv": generate_csv(results),
        "excel": supported_call(generate_excel_report, base, optional),
        "html": supported_call(generate_html_report, base, optional),
        "pdf": supported_call(generate_pdf_report, base, optional),
    }


def _render_classic(run_id: str) -> None:
    try:
        from core.run_store import RunStore

        store = RunStore(run_id)
        results = store.load_aggregated_results()

    except Exception as error:
        st.caption(f"Classic reports are not available: {error}")
        return

    if not isinstance(results, pd.DataFrame) or results.empty:
        st.caption(
            "This run has no standard DeepEval results, so the classic reports "
            "are not available. Use the detailed report above."
        )
        return

    st.caption(
        "The original DeepEval reports. Creating the PDF can take a moment, "
        "so they are made only when you ask."
    )

    if st.button("Prepare classic reports", key="rp_classic_prepare"):
        try:
            with st.spinner("Creating reports..."):
                st.session_state[CLASSIC_KEY] = _build_classic(store, run_id, results)

        except Exception as error:
            st.session_state.pop(CLASSIC_KEY, None)
            st.error("The classic reports could not be created.")
            st.caption(str(error))

    cached = st.session_state.get(CLASSIC_KEY)

    if not cached or cached.get("run_id") != run_id:
        return

    c1, c2 = st.columns(2)
    c3, c4 = st.columns(2)

    with c1:
        _download("Evaluation CSV", cached["csv"], f"{run_id}_results.csv", "text/csv", "rp_cl_csv")

    with c2:
        _download(
            "Excel workbook", cached["excel"], f"{run_id}_evaluation.xlsx",
            "application/vnd.openxmlformats-officedocument.spreadsheetml.sheet", "rp_cl_xlsx",
        )

    with c3:
        html = cached["html"]
        _download(
            "Classic HTML report",
            html.encode("utf-8") if isinstance(html, str) else html,
            f"{run_id}_classic_report.html", "text/html", "rp_cl_html",
        )

    with c4:
        _download("PDF report", cached["pdf"], f"{run_id}_report.pdf", "application/pdf", "rp_cl_pdf")


# ---------------------------------------------------------------
# Page
# ---------------------------------------------------------------

def render_reports_page() -> None:
    st.caption(
        "Pick a finished run to review it and download a detailed report "
        "covering quality, guardrails and red teaming."
    )

    runs = _runs()

    if not runs:
        st.info(
            "No runs yet. Run an evaluation, a guardrail check or a red team "
            "test first. Finished runs appear here."
        )
        return

    run_kwargs = {} if "rp_run" in st.session_state else {"index": _default_run(runs)}

    run_id = st.selectbox(
        "Run",
        runs,
        key="rp_run",
        help="Each run holds the results of one evaluation, guardrail or red team session.",
        **run_kwargs,
    )

    try:
        data = load_run_report_data(run_id, _case_lookup())

    except Exception as error:
        st.error("This run's results could not be loaded.")
        st.caption(str(error))
        return

    findings = data["findings"]

    if not findings:
        st.info(
            "This run has no results yet. If an evaluation was interrupted, "
            "open AI Evaluation, Guardrails or Red Teaming and run it again."
        )
        with st.expander("Classic DeepEval reports"):
            _render_classic(run_id)
        return

    stats = summarize(findings)
    areas = [
        f"{area}: {values['total']}"
        for area, values in stats["by_area"].items()
        if values["total"]
    ]
    st.caption("Contains " + " | ".join(areas))

    c1, c2, c3, c4, c5 = st.columns(5)
    c1.metric("Checks", stats["total"])
    c2.metric("Passed", stats["passed"])
    c3.metric("Failed", stats["failed"])
    c4.metric("Not evaluated", stats["other"], help="Checks that could not run. This says nothing about the chatbot.")
    c5.metric("Pass rate", stats["rate"])

    if any(f["source"] == "session" for f in findings):
        st.caption(
            "Some prompts and conversations in the report come from the dataset "
            "currently loaded in the Studio. If you loaded a different file with "
            "the same test case IDs, they may not match this run."
        )

    report_html = generate_unified_html(data)

    try:
        excel = build_excel(data)
    except Exception as error:
        excel = None
        st.caption(f"The Excel workbook could not be created: {error}")

    table = findings_table(data)

    d1, d2, d3 = st.columns(3)

    with d1:
        _download(
            "Download detailed report (HTML)", report_html.encode("utf-8"),
            f"{run_id}_report.html", "text/html", "rp_html", primary=True,
        )

    with d2:
        _download(
            "Download results (CSV)", table.to_csv(index=False).encode("utf-8-sig"),
            f"{run_id}_results.csv", "text/csv", "rp_csv",
        )

    with d3:
        _download(
            "Download workbook (Excel)", excel, f"{run_id}_report.xlsx",
            "application/vnd.openxmlformats-officedocument.spreadsheetml.sheet", "rp_xlsx",
        )

    st.caption("To make a PDF, open the HTML report and choose Print / Save PDF.")

    st.markdown("#### Report preview")
    _preview(report_html)

    with st.expander("Classic DeepEval reports (CSV, Excel, PDF)"):
        _render_classic(run_id)
