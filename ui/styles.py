"""Single source of all Studio visual styling (including light/dark palettes)."""
from __future__ import annotations

import streamlit as st

PALETTES = {
    "Light": {
        "background": "#FFFFFF", "secondary": "#F7F7F7", "sidebar": "#FAFAFA",
        "card": "#FFFFFF", "text": "#222222", "muted": "#777777", "border": "#E5E5E5",
        "button": "#222222", "button_text": "#FFFFFF",
    },
    "Dark": {
        "background": "#171717", "secondary": "#202020", "sidebar": "#1C1C1C",
        "card": "#222222", "text": "#F5F5F5", "muted": "#A3A3A3", "border": "#333333",
        "button": "#F5F5F5", "button_text": "#171717",
    },
}


def apply_styles(theme: str | None = None) -> None:
    """Apply neutral styling using the chosen palette; no per-page CSS."""
    palette = PALETTES.get(theme or st.session_state.get("studio_theme", "Light"), PALETTES["Light"])
    variables = "\n".join(f"--studio-{key}: {value};" for key, value in palette.items())
    st.markdown(f"""
<style>
:root {{ {variables} }}
html, body, [class*="css"] {{ font-family: Inter, -apple-system, BlinkMacSystemFont, "Segoe UI", sans-serif; }}
.stApp, [data-testid="stAppViewContainer"], [data-testid="stMain"] {{
    background: var(--studio-background); color: var(--studio-text);
}}
[data-testid="stWidgetLabel"] {{ color: var(--studio-text); }}
[data-testid="stSidebar"], [data-testid="stSidebarContent"] {{
    background: var(--studio-sidebar); border-right: 1px solid var(--studio-border);
}}
[data-testid="stSidebar"] .block-container {{ padding-top: 1.35rem; }}
[data-testid="stSidebar"] hr {{ border-color: var(--studio-border); margin: .9rem 0; }}
.block-container {{ max-width: 1320px; padding-top: 1.45rem; padding-bottom: 3rem; }}
h1, h2, h3, h4, p, label, span {{ color: inherit; }}
h1 {{ font-size: 1.8rem !important; line-height: 1.25 !important; font-weight: 650 !important; letter-spacing: -.035em; }}
h2 {{ font-size: 1.18rem !important; font-weight: 600 !important; letter-spacing: -.018em; }}
h3 {{ font-size: 1.02rem !important; font-weight: 600 !important; }}
[data-testid="stCaptionContainer"], .studio-subtitle, .studio-kicker {{ color: var(--studio-muted) !important; }}
.studio-kicker {{ font-size: .74rem; font-weight: 600; letter-spacing: .08em; text-transform: uppercase; }}
.studio-subtitle {{ font-size: .94rem; margin: -.35rem 0 1.15rem; }}
.studio-brand {{ font-size: 1.04rem; font-weight: 680; line-height: 1.35; letter-spacing: -.025em; color: var(--studio-text); }}
.studio-brand span {{ display: block; font-size: .75rem; font-weight: 400; letter-spacing: 0; color: var(--studio-muted); margin-top: .17rem; }}
[data-testid="stMetric"] {{ border: 1px solid var(--studio-border); border-radius: 8px; padding: 14px 16px; background: var(--studio-card); }}
[data-testid="stMetricLabel"] {{ font-size: .81rem; color: var(--studio-muted); }}
[data-testid="stMetricValue"] {{ font-size: 1.45rem; font-weight: 620; color: var(--studio-text); }}
[data-testid="stVerticalBlockBorderWrapper"], [data-testid="stExpander"], [data-testid="stForm"] {{
    border: 1px solid var(--studio-border) !important; border-radius: 8px !important;
    box-shadow: none !important; background: var(--studio-card);
}}
[data-testid="stDataFrame"], [data-testid="stTable"] {{ border-radius: 6px; }}
.stButton button, .stDownloadButton button, [data-testid="stFormSubmitButton"] button {{
    border-radius: 6px; min-height: 38px; font-weight: 550; box-shadow: none; transition: none;
}}
.stButton button[kind="primary"], .stDownloadButton button[kind="primary"], [data-testid="stFormSubmitButton"] button[kind="primary"] {{
    background: var(--studio-button); color: var(--studio-button_text); border: 1px solid var(--studio-button);
}}
.stButton button[kind="secondary"], .stDownloadButton button[kind="secondary"] {{
    color: var(--studio-text); border: 1px solid var(--studio-border); background: var(--studio-card);
}}
[data-testid="stSidebar"] [role="radiogroup"] {{ gap: .2rem; }}
[data-testid="stSidebar"] [role="radiogroup"] label {{ padding: .26rem 0; }}
[data-testid="stTabs"] button {{ font-weight: 550; font-size: .87rem; }}
[data-testid="stTabs"] [aria-selected="true"] {{ border-bottom-color: var(--studio-text) !important; }}
input, textarea, [data-baseweb="select"] > div {{
    border-radius: 6px !important; color: var(--studio-text) !important;
    background: var(--studio-card) !important; border-color: var(--studio-border) !important;
}}
input::placeholder, textarea::placeholder {{ color: var(--studio-muted) !important; }}
div[data-testid="stAlert"] {{ border-radius: 7px; box-shadow: none; }}
hr {{ border-color: var(--studio-border); opacity: 1; }}
@media (max-width: 900px) {{ .block-container {{ padding-left: 1rem; padding-right: 1rem; }} }}
</style>
""", unsafe_allow_html=True)
