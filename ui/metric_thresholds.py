"""Pass scores for metrics.

A response passes a metric when its score is at least the pass score.

* Standard metrics (Correctness, Relevancy ...): saved in
  st.session_state["metric_settings"], where the evaluation engine already
  reads thresholds from, so a change applies to the next run and is saved
  in that run's configuration.
* Custom single-turn metrics: a pass score for this session only, kept in
  st.session_state["ew_custom_thresholds"]. The saved metric is unchanged.
* Conversation metrics: fixed in the Studio, so they are shown read-only.
"""

from __future__ import annotations

from copy import deepcopy
from typing import Any

import streamlit as st

from evaluation.metrics.catalog import METRIC_CATALOG


KEY_PREFIX = "ew_thr_"
CUSTOM_PREFIX = "ew_cthr_"
CUSTOM_STORE_KEY = "ew_custom_thresholds"
FALLBACK = 0.70


def _settings() -> dict[str, Any]:
    """Catalog plus any saved changes, always as complete entries.

    Complete entries matter: the existing page replaces a metric's whole
    entry when it merges saved settings, so saving only the threshold
    would drop the metric's instructions and required fields.
    """
    merged = deepcopy(METRIC_CATALOG)
    current = st.session_state.get("metric_settings")

    if isinstance(current, dict):
        for name, config in current.items():
            if isinstance(config, dict):
                merged[name] = {**merged.get(name, {}), **config}

    return merged


def _clamp(value: Any, fallback: float = FALLBACK) -> float:
    try:
        number = float(value)
    except (TypeError, ValueError):
        return fallback

    if number != number:  # NaN
        return fallback

    return round(min(max(number, 0.0), 1.0), 2)


def _default(name: str) -> float:
    return _clamp(METRIC_CATALOG.get(name, {}).get("threshold"))


def _on_change(name: str) -> None:
    settings = _settings()

    if name not in settings:
        return

    settings[name]["threshold"] = _clamp(
        st.session_state.get(KEY_PREFIX + name), _default(name)
    )
    st.session_state["metric_settings"] = settings


def _reset(names: list[str]) -> None:
    settings = _settings()

    for name in names:
        if name in METRIC_CATALOG and name in settings:
            settings[name]["threshold"] = _default(name)
            st.session_state[KEY_PREFIX + name] = _default(name)

    st.session_state["metric_settings"] = settings


def changed_pass_scores() -> dict[str, float]:
    """Standard metrics whose pass score differs from the default."""
    return {
        name: _clamp(config.get("threshold"), _default(name))
        for name, config in _settings().items()
        if name in METRIC_CATALOG
        and abs(_clamp(config.get("threshold"), _default(name)) - _default(name)) > 1e-9
    }


# ---------------------------------------------------------------
# Custom single-turn metrics (this session only)
# ---------------------------------------------------------------

def _overrides() -> dict[str, float]:
    store = st.session_state.get(CUSTOM_STORE_KEY)
    return store if isinstance(store, dict) else {}


def custom_pass_score(metric: dict[str, Any]) -> float:
    """Pass score to use for a custom metric: session override or its own."""
    own = _clamp(metric.get("threshold"))
    return _clamp(_overrides().get(metric.get("metric_id")), own)


def apply_custom_pass_scores(configs: dict[str, dict[str, Any]]) -> dict[str, dict[str, Any]]:
    """Copy of custom metric configs with the chosen pass scores applied."""
    result = {}

    for metric_id, config in configs.items():
        updated = dict(config)
        updated["threshold"] = custom_pass_score({**config, "metric_id": metric_id})
        result[metric_id] = updated

    return result


def _on_custom_change(metric_id: str) -> None:
    store = dict(_overrides())
    store[metric_id] = _clamp(st.session_state.get(CUSTOM_PREFIX + metric_id))
    st.session_state[CUSTOM_STORE_KEY] = store


def _changed_custom(custom: dict[str, dict[str, Any]]) -> dict[str, float]:
    return {
        mid: custom_pass_score(metric)
        for mid, metric in custom.items()
        if abs(custom_pass_score(metric) - _clamp(metric.get("threshold"))) > 1e-9
    }


def _reset_all(names: list[str], custom: dict[str, dict[str, Any]]) -> None:
    _reset(names)
    store = dict(_overrides())

    for metric_id, metric in custom.items():
        store.pop(metric_id, None)
        st.session_state[CUSTOM_PREFIX + metric_id] = _clamp(metric.get("threshold"))

    st.session_state[CUSTOM_STORE_KEY] = store


# ---------------------------------------------------------------
# Screen
# ---------------------------------------------------------------

def render_pass_scores(
    names: list[str] | None = None,
    custom: dict[str, dict[str, Any]] | None = None,
    fixed: dict[str, dict[str, Any]] | None = None,
) -> None:
    """Pass-score controls.

    names:  standard metrics to show (default: every enabled one).
    custom: custom single-turn metrics to show, keyed by metric ID.
    fixed:  conversation metrics to list read-only, keyed by metric ID.
    """
    settings = _settings()
    custom = custom or {}
    fixed = fixed or {}

    enabled = [n for n, c in settings.items() if c.get("enabled", True)]
    shown = enabled if names is None else [n for n in names if n in settings]

    if not shown and not custom and not fixed:
        st.info("Choose metrics above to set their pass scores.")
        return

    if shown:
        st.markdown("**Standard metrics**")
        columns = st.columns(2)

        for index, name in enumerate(shown):
            key = KEY_PREFIX + name

            if key not in st.session_state:
                st.session_state[key] = _clamp(
                    settings[name].get("threshold"), _default(name)
                )

            columns[index % 2].slider(
                name,
                min_value=0.0,
                max_value=1.0,
                step=0.05,
                key=key,
                on_change=_on_change,
                args=(name,),
                help=str(settings[name].get("description") or "").strip() or None,
            )

    if custom:
        st.markdown("**Custom metrics**")
        columns = st.columns(2)

        for index, (metric_id, metric) in enumerate(custom.items()):
            key = CUSTOM_PREFIX + metric_id

            if key not in st.session_state:
                st.session_state[key] = custom_pass_score(
                    {**metric, "metric_id": metric_id}
                )

            columns[index % 2].slider(
                str(metric.get("name") or metric_id),
                min_value=0.0,
                max_value=1.0,
                step=0.05,
                key=key,
                on_change=_on_custom_change,
                args=(metric_id,),
                help="Applies to your runs in this session. The saved metric is not changed.",
            )

    if fixed:
        st.markdown("**Conversation metrics**")
        st.dataframe(
            [
                {
                    "Metric": str(m.get("name") or mid),
                    "Pass score": (
                        f"{_clamp(m.get('threshold')):.2f}"
                        if m.get("threshold") is not None
                        else "set by the Studio"
                    ),
                }
                for mid, m in fixed.items()
            ],
            hide_index=True,
            width="stretch",
        )
        st.caption("Conversation metrics use fixed pass scores. Custom conversation metrics can be changed in Custom Metrics.")

    changed = changed_pass_scores()
    changed = {n: v for n, v in changed.items() if n in shown} if names is not None else changed
    changed_custom = _changed_custom(custom)

    if changed or changed_custom:
        labels = [f"{n} {v:.2f}" for n, v in changed.items()]
        labels += [
            f"{custom[m].get('name', m)} {v:.2f}" for m, v in changed_custom.items()
        ]
        st.caption("Changed from the default: " + ", ".join(labels))

    st.button(
        "Reset pass scores to defaults",
        on_click=_reset_all,
        args=(shown, custom),
        disabled=not (changed or changed_custom),
        key="ew_thr_reset",
    )
