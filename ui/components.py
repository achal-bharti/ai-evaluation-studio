"""Small reusable presentation helpers; evaluation behavior stays in workspace modules."""
from __future__ import annotations

import pandas as pd
import streamlit as st


def section(title: str, description: str = "") -> None:
    st.subheader(title)
    if description:
        st.caption(description)


def empty_state(message: str, next_step: str = "") -> None:
    st.info(f"{message} {next_step}".strip(), icon="ℹ️")


def status_table(data: pd.DataFrame, *, columns: list[str] | None = None) -> None:
    """Readable status-first table without mutating underlying stored values."""
    if data is None or data.empty:
        empty_state("No results to display yet.")
        return
    shown = data.copy()
    if columns:
        shown = shown[[name for name in columns if name in shown.columns]]
    if "status" in shown.columns:
        shown["status"] = shown["status"].fillna("NOT_EVALUATED").astype(str).str.upper()
    st.dataframe(shown, hide_index=True, width="stretch")


def navigate(destination: str) -> None:
    st.session_state["primary_navigation"] = destination
    st.rerun()
