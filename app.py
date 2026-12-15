import streamlit as st

from ui.dataset_page import render_dataset_page
from ui.evaluation_page import render_evaluation_page
from ui.guardrails_page import render_guardrails_page
from ui.overview_page import render_overview_page
from ui.redteam_page import render_redteam_page
from ui.reports_page import render_reports_page
from ui.shell import apply_global_styles, render_header, render_sidebar
from ui.settings_page import render_settings_page
from ui.evaluation_page import render_custom_metrics_page
from ui.state import initialize_session_state


st.set_page_config(
    page_title="AI Evaluation Studio",
    page_icon="◫",
    layout="wide",
    initial_sidebar_state="expanded",
)

apply_global_styles()
initialize_session_state()

page = render_sidebar()
render_header(page)

PAGES = {
    "Home": render_overview_page,
    "Datasets": render_dataset_page,
    "AI Evaluation": render_evaluation_page,
    "Custom Metrics": render_custom_metrics_page,
    "Guardrails": render_guardrails_page,
    "Red Teaming": render_redteam_page,
    "Results & Reports": render_reports_page,
    "Settings": render_settings_page,
}

PAGES[page]()
