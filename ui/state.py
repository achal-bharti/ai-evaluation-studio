from copy import deepcopy
from inspect import signature
from typing import Any, Callable

import pandas as pd
import streamlit as st

from core.run_store import RunStore
from evaluation.metrics.catalog import METRIC_CATALOG
from ui.state_bridge import selected_dataset

SESSION_DEFAULTS = {
    "studio_theme": "Light",
    "primary_navigation": "Home",
    "dataset": None,
    "validation": None,
    "dataset_fingerprint": None,
    "dataset_name": None,
    "selected_ids": [],
    "metric_config": {},
    "metric_settings": None,
    "evaluation_type": "All",
    "current_run_id": None,
    "raw_results": None,
    "results": None,
    "guardrail_results": None,
    "redteam_results": None,
    "promptfoo_eval_id": None,
    "guardrail_workspace_section": "Ready-made guardrails",
    "redteam_workspace_section": "Predefined tests",
}


def initialize_session_state() -> None:
    """Create all cross-page state in one place."""
    for key, value in SESSION_DEFAULTS.items():
        if key not in st.session_state:
            st.session_state[key] = value

    if st.session_state.metric_settings is None:
        st.session_state.metric_settings = deepcopy(METRIC_CATALOG)


def empty_frame(value: Any) -> bool:
    return value is None or (
        isinstance(value, pd.DataFrame) and value.empty
    )




def safe_store_load(store: RunStore, method_name: str) -> pd.DataFrame:
    method = getattr(store, method_name, None)
    if method is None:
        return pd.DataFrame()

    try:
        value = method()
    except (FileNotFoundError, OSError, ValueError):
        return pd.DataFrame()

    return value if value is not None else pd.DataFrame()


def open_run(run_id: str) -> None:
    """Load the complete persisted run into shared session state."""
    store = RunStore(run_id)
    st.session_state.current_run_id = run_id
    st.session_state.raw_results = safe_store_load(
        store, "load_raw_results"
    )
    st.session_state.results = safe_store_load(
        store, "load_aggregated_results"
    )
    st.session_state.guardrail_results = safe_store_load(
        store, "load_guardrail_results"
    )
    st.session_state.redteam_results = safe_store_load(
        store, "load_redteam_results"
    )


def load_optional_run_result(
    store: RunStore,
    session_key: str,
    loader_name: str,
) -> pd.DataFrame:
    value = st.session_state.get(session_key)
    if empty_frame(value):
        value = safe_store_load(store, loader_name)
        st.session_state[session_key] = value
    return value if value is not None else pd.DataFrame()


def supported_call(
    function: Callable[..., Any],
    required_kwargs: dict[str, Any],
    optional_kwargs: dict[str, Any] | None = None,
) -> Any:
    """Call old or enhanced report generators without breaking either."""
    kwargs = dict(required_kwargs)
    accepted = signature(function).parameters

    for key, value in (optional_kwargs or {}).items():
        if key in accepted:
            kwargs[key] = value

    return function(**kwargs)
