"""Saved-run dashboard. All figures come from local persisted run artifacts."""
from __future__ import annotations

import json
from pathlib import Path

import pandas as pd
import streamlit as st

from core.run_store import RUNS_DIR
from ui.components import empty_state, navigate, section
from ui.state import open_run


def _read_csv(path: Path) -> pd.DataFrame:
    if not path.is_file():
        return pd.DataFrame()
    try:
        return pd.read_csv(path)
    except (OSError, UnicodeError, pd.errors.ParserError, pd.errors.EmptyDataError):
        return pd.DataFrame()


def _read_json_list(path: Path) -> list[dict]:
    if not path.is_file():
        return []
    try:
        value = json.loads(path.read_text(encoding="utf-8-sig"))
        return [row for row in value if isinstance(row, dict)] if isinstance(value, list) else []
    except (OSError, UnicodeError, ValueError):
        return []


def _passed(value: object) -> bool | None:
    if isinstance(value, bool):
        return value
    if pd.isna(value):
        return None
    text = str(value).strip().lower()
    if text in {"true", "1", "pass", "passed"}:
        return True
    if text in {"false", "0", "fail", "failed"}:
        return False
    return None


def _score_rows(frame: pd.DataFrame) -> list[float]:
    if frame.empty:
        return []
    score_column = "final_score" if "final_score" in frame else "score"
    if score_column not in frame:
        return []
    scores = pd.to_numeric(frame[score_column], errors="coerce")
    # A missing score is never treated as zero or a completed evaluation.
    if "status" in frame:
        scores = scores[frame["status"].astype(str).str.upper().isin(["PASS", "FAIL"])]
    return [float(score) for score in scores.dropna() if 0 <= score <= 1]


def load_dashboard_data(runs_dir: Path = RUNS_DIR) -> dict:
    """Read saved CSV and multi-turn JSON; never create or change a run."""
    records: list[dict] = []
    all_scores: list[float] = []
    guardrail_status: list[bool] = []
    test_cases: set[str] = set()
    activity: list[dict] = []
    if runs_dir.is_dir():
        folders = sorted((path for path in runs_dir.iterdir() if path.is_dir()), key=lambda p: p.name, reverse=True)
    else:
        folders = []
    for folder in folders:
        quality = _read_csv(folder / "results.csv")
        custom = _read_csv(folder / "custom_metric_results.csv")
        guardrails = _read_csv(folder / "guardrail_results.csv")
        redteam = _read_csv(folder / "redteam_results.csv")
        multi_quality = _read_json_list(folder / "multiturn_quality.json")
        multi_guardrails = _read_json_list(folder / "multiturn_guardrails.json")
        multi_redteam = _read_json_list(folder / "multiturn_redteam.json")
        dataset = _read_csv(folder / "dataset.csv")
        for frame in (quality, custom, guardrails, redteam):
            for name in ("id", "test_id", "scenario_id"):
                if name in frame:
                    test_cases.update(str(value).strip() for value in frame[name].dropna() if str(value).strip())
                    break
        for rows in (multi_quality, multi_guardrails, multi_redteam):
            for item in rows:
                identifier = item.get("scenario_id") or item.get("conversation_id")
                if identifier:
                    test_cases.add(str(identifier))
        scores = _score_rows(quality) + _score_rows(custom)
        scores += [float(value) for item in multi_quality if
                   (value := pd.to_numeric(item.get("score"), errors="coerce")) is not None
                   and pd.notna(value) and 0 <= value <= 1
                   and str(item.get("status", "")).upper() in {"PASS", "FAIL"}]
        all_scores.extend(scores)
        if "passed" in guardrails:
            guardrail_status.extend(value for item in guardrails["passed"] if (value := _passed(item)) is not None)
        elif "status" in guardrails:
            guardrail_status.extend(value for item in guardrails["status"] if (value := _passed(item)) is not None)
        for item in multi_guardrails:
            value = _passed(item.get("passed", item.get("status")))
            if value is not None:
                guardrail_status.append(value)
        total = sum([len(quality), len(custom), len(guardrails), len(redteam), len(multi_quality), len(multi_guardrails), len(multi_redteam)])
        if not total:
            continue  # Ignore config-only/empty run folders.
        # Count dataset case IDs only for runs with actual evaluation results.
        if "id" in dataset:
            test_cases.update(str(value).strip() for value in dataset["id"].dropna() if str(value).strip())
        mode = ", ".join(label for label, count in [
            ("Quality", len(quality) + len(custom) + len(multi_quality)),
            ("Guardrails", len(guardrails) + len(multi_guardrails)),
            ("Red Team", len(redteam) + len(multi_redteam)),
        ] if count)
        stamp = folder.name[:15]
        date = f"{stamp[:4]}-{stamp[4:6]}-{stamp[6:8]} {stamp[9:11]}:{stamp[11:13]}" if len(stamp) == 15 and stamp[:8].isdigit() and stamp[9:15].isdigit() else folder.name
        records.append({
            "Run ID": folder.name, "Date": date, "Type": mode, "Results": total,
            "Average score": round(sum(scores) / len(scores) * 100, 1) if scores else None,
        })
        activity.append({"Date": date, "Activity": f"{mode} results saved", "Run ID": folder.name})
    return {
        "runs": records, "activity": activity, "total_runs": len(records),
        "average_score": sum(all_scores) / len(all_scores) * 100 if all_scores else None,
        "guardrail_pass_rate": sum(guardrail_status) / len(guardrail_status) * 100 if guardrail_status else None,
        "test_cases": len(test_cases), "scored_results": len(all_scores),
        "guardrail_checks": len(guardrail_status),
    }


def render_overview_page() -> None:
    data = load_dashboard_data()
    section("Evaluation overview", "Metrics below reflect persisted results, including completed multi-turn checks.")
    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Total Evaluation Runs", data["total_runs"], help="Saved runs with at least one result; empty run folders are excluded.")
    c2.metric("Average Evaluation Score", f"{data['average_score']:.1f}%" if data["average_score"] is not None else "—", help="Mean of scored quality results (0–1), excluding incomplete / unscored results.")
    c3.metric("Guardrail Pass Rate", f"{data['guardrail_pass_rate']:.1f}%" if data["guardrail_pass_rate"] is not None else "—", help="Passed / completed persisted guardrail results; incomplete checks are excluded.")
    c4.metric("Total Test Cases", data["test_cases"], help="Distinct nonempty test IDs across saved datasets and results.")

    st.write("")
    section("Quick access", "Begin with a dataset, then choose the check you need.")
    actions = [
        ("Upload datasets", "Datasets"), ("Run an evaluation", "AI Evaluation"),
        ("Configure guardrails", "Guardrails"), ("Review reports", "Results & Reports"),
    ]
    for column, (label, destination) in zip(st.columns(4), actions):
        if column.button(label, width="stretch", key=f"quick_{destination}"):
            navigate(destination)
    st.write("")
    section("Recent evaluation runs")
    if not data["runs"]:
        empty_state("No saved results yet.", "Upload a dataset, then run an evaluation to see its results here.")
        return
    st.dataframe(pd.DataFrame(data["runs"][:8]), hide_index=True, width="stretch")
    selected_run = st.selectbox("Open a saved run", options=[record["Run ID"] for record in data["runs"][:30]], key="home_open_run")
    if st.button("View run details", key="home_view_run"):
        open_run(selected_run)
        navigate("Results & Reports")
    left, right = st.columns([3, 2], gap="large")
    with left:
        section("Evaluation performance", "Average score per scored run; only completed quality assessments are included.")
        chart = pd.DataFrame([
            {"Run": record["Date"], "Average score (%)": record["Average score"]}
            for record in reversed(data["runs"]) if record["Average score"] is not None
        ])
        if chart.empty:
            empty_state("No scored evaluations are available yet.")
        else:
            st.line_chart(chart.set_index("Run"), y="Average score (%)", color="#777777", height=240)
    with right:
        section("Recent activity", "Latest persisted evaluation work.")
        st.dataframe(pd.DataFrame(data["activity"][:6])[["Date", "Activity"]], hide_index=True, width="stretch")
