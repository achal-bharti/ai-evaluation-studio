"""Common sidebar and page headers. No evaluation or provider logic lives here."""
from __future__ import annotations

import hashlib

import pandas as pd
import streamlit as st

from core.validation import validate_dataset
from ui.styles import apply_styles

NAVIGATION = [
    "Home", "Datasets", "AI Evaluation",
    "Guardrails", "Red Teaming", "Results & Reports", "Settings",
]
NAVIGATION_ICONS = {
    "Home": "⌂", "Datasets": "▤", "AI Evaluation": "◎",
    "Guardrails": "◇", "Red Teaming": "⚑", "Results & Reports": "▥", "Settings": "⚙",
}
PAGE_DESCRIPTIONS = {
    "Home": "Overview of saved evaluations, quality, and safety checks.",
    "Datasets": "Upload, validate, and select test cases for evaluation.",
    "AI Evaluation": "Choose test cases and metrics, run quality evaluations, and review the results.",
    "Guardrails": "Create and run deterministic safety and policy checks.",
    "Red Teaming": "Test how captured AI responses handle adversarial inputs.",
    "Results & Reports": "Review saved findings and download evidence reports.",
    "Settings": "Choose appearance and inspect local environment requirements.",
}


def apply_global_styles() -> None:
    """Compatibility entrypoint for existing callers."""
    apply_styles()


def _load_uploaded_dataset(uploaded_file) -> None:
    """Reuse existing CSV validation and cross-workspace session selection."""
    payload = uploaded_file.getvalue()
    fingerprint = hashlib.sha256(payload).hexdigest()
    if fingerprint == st.session_state.get("dataset_fingerprint"):
        return
    dataframe = pd.read_csv(uploaded_file)
    validation = validate_dataset(dataframe)
    dataset = validation["dataframe"]
    valid_df = dataset.drop(index=list(validation.get("invalid_row_indexes", set())), errors="ignore")
    st.session_state.dataset = dataset
    st.session_state.validation = validation
    st.session_state.dataset_fingerprint = fingerprint
    st.session_state.dataset_name = uploaded_file.name
    st.session_state.selected_ids = valid_df["id"].astype(str).tolist() if "id" in valid_df else []
    st.session_state.dataset_selected_ids = list(st.session_state.selected_ids)
    for key in ("dataset_type_filter", "dataset_category_filter", "setup_metrics"):
        st.session_state.pop(key, None)
    for key in list(st.session_state):
        if key.startswith("case_metrics_"):
            del st.session_state[key]


def render_sidebar() -> str:
    st.sidebar.markdown(
        '<div class="studio-brand">◫ &nbsp; AI Evaluation Studio'
        '<span>Quality · Safety · Security</span></div>',
        unsafe_allow_html=True,
    )
    st.sidebar.write("")
    page = st.sidebar.radio(
        "Workspace", NAVIGATION,
        format_func=lambda item: f"{NAVIGATION_ICONS[item]}   {item}",
        key="primary_navigation", label_visibility="collapsed",
    )
    return page


def render_header(page: str) -> None:
    st.markdown('<div class="studio-kicker">AI Evaluation Studio / Workspace</div>', unsafe_allow_html=True)
    st.title(page)
    st.markdown(f'<div class="studio-subtitle">{PAGE_DESCRIPTIONS[page]}</div>', unsafe_allow_html=True)
