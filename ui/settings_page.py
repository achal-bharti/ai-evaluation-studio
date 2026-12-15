"""Presentation preferences and non-secret dependency guidance."""
from __future__ import annotations

import shutil

import streamlit as st

from ui.components import section


def render_settings_page() -> None:
    section("Appearance", "Select a comfortable palette for long evaluation sessions.")
    st.radio("Color theme", ["Light", "Dark"], horizontal=True, key="studio_theme")
    st.caption("Your theme is kept for this browser session; reload the page after changing it if a widget retains its prior color.")
    st.divider()
    section("Local tools", "External providers are invoked only when you start an evaluation.")
    st.write("GitHub Copilot CLI:", "Available" if shutil.which("copilot") else "Not detected in PATH")
    st.write("Node / Promptfoo:", "npx available" if shutil.which("npx") or shutil.which("npx.cmd") else "npx not detected in PATH")
    with st.expander("Provider setup and advanced information"):
        st.caption("Evaluation providers: GitHub Copilot CLI, Gemini, and Groq. Configure credentials in your local environment, not in dataset files.")
        st.caption("Promptfoo uses Node.js / npx. DeepEval powers LLM scoring; local guardrails work independently of judge credentials.")
