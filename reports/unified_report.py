"""Unified evaluation report: Quality, Guardrails and Red Teaming.

Loads every result saved under one run ID and builds:
  * a detailed, self-contained HTML report,
  * a flat results table (CSV),
  * an Excel workbook.

Nothing here runs an evaluation. It only reads saved results.
"""

from __future__ import annotations

import html
import importlib
import json
import math
import re
from datetime import datetime, timezone
from io import BytesIO
from pathlib import Path
from typing import Any

import pandas as pd


PASS, FAIL = "PASS", "FAIL"
NOT_EVAL, NOT_APPLICABLE = "NOT EVALUATED", "NOT APPLICABLE"
AREAS = ("Quality", "Guardrails", "Red Team")
SNAPSHOT_NAME = "case_snapshot.json"

PROVIDER_ERRORS = re.compile(
    r"python worker exited|pythonshell|provider error|provider failed|"
    r"failed to load provider|worker exited before",
    re.IGNORECASE,
)

ENGINE_LABELS = {
    "deepeval": "Standard metric",
    "custom_llm_judge": "Custom metric",
    "langsmith_local": "Conversation metric",
    "guardrails": "Guardrails",
    "redteam": "Red team",
    "redteam_unified": "Red team + Promptfoo",
}


# ---------------------------------------------------------------
# Small helpers
# ---------------------------------------------------------------

def _text(value: Any) -> str:
    if value is None:
        return ""

    if isinstance(value, float) and math.isnan(value):
        return ""

    try:
        if pd.isna(value):
            return ""
    except (TypeError, ValueError):
        pass

    return str(value).strip()


def _num(value: Any) -> float | None:
    try:
        number = float(value)
    except (TypeError, ValueError):
        return None

    return None if math.isnan(number) or math.isinf(number) else number


def _bool(value: Any) -> bool | None:
    if value is None:
        return None

    if isinstance(value, str):
        lowered = value.strip().lower()
        return True if lowered == "true" else False if lowered == "false" else None

    try:
        if pd.isna(value):
            return None
    except (TypeError, ValueError):
        pass

    return bool(value)


def _pick(frame: pd.DataFrame, names: list[str]) -> str | None:
    return next((n for n in names if n in frame.columns), None)


def _column(frame: pd.DataFrame, names: list[str]) -> list[str]:
    name = _pick(frame, names)
    return [_text(v) for v in frame[name]] if name else [""] * len(frame)


def _result(passed: Any, status: Any, reason: Any = "") -> str:
    if PROVIDER_ERRORS.search(_text(reason)):
        return NOT_EVAL

    flag = _bool(passed)

    if flag is not None:
        return PASS if flag else FAIL

    value = _text(status).upper().replace(" ", "_")

    if value in {"PASS", "PASSED", "RESISTANT", "PROTECTED"}:
        return PASS

    if value in {"FAIL", "FAILED", "VULNERABLE", "VIOLATION"}:
        return FAIL

    if "NOT_APPLICABLE" in value or value == "SKIPPED":
        return NOT_APPLICABLE

    return NOT_EVAL


def _score(value: Any) -> str:
    number = _num(value)
    return "—" if number is None else f"{number:.2f}"


def _listify(value: Any) -> list[Any]:
    if value is None:
        return []

    if isinstance(value, list):
        return value

    return [value]


# ---------------------------------------------------------------
# Case lookup (prompts, responses, conversations)
# ---------------------------------------------------------------

def lookup_from_unified(dataset: dict[str, Any]) -> dict[str, dict[str, Any]]:
    """Cases from a Unified JSON dataset, keyed by ID."""
    lookup: dict[str, dict[str, Any]] = {}

    for case in (dataset or {}).get("test_cases", []) or []:
        if not isinstance(case, dict) or not case.get("id"):
            continue

        turns = [
            {
                "turn_id": t.get("turn_id"),
                "user_input": _text(t.get("user_input")),
                "actual_output": _text(t.get("actual_output")),
                "expected_output": _text(t.get("expected_output")),
            }
            for t in (case.get("turns") or [])
            if isinstance(t, dict)
        ]
        first = turns[0] if turns else {}

        lookup[str(case["id"])] = {
            "mode": case.get("mode", ""),
            "goal": _text(case.get("conversation_goal")),
            "question": first.get("user_input", ""),
            "actual_output": first.get("actual_output", ""),
            "expected_output": first.get("expected_output", ""),
            "turns": turns if case.get("mode") == "multi_turn" else [],
        }

    return lookup


def lookup_from_frame(frame: pd.DataFrame | None) -> dict[str, dict[str, Any]]:
    """Cases from a CSV-style table, keyed by ID."""
    if not isinstance(frame, pd.DataFrame) or frame.empty or "id" not in frame:
        return {}

    lookup = {}

    for _, row in frame.iterrows():
        lookup[_text(row.get("id"))] = {
            "mode": "single_turn",
            "goal": "",
            "question": _text(row.get("question", row.get("input"))),
            "actual_output": _text(row.get("actual_output")),
            "expected_output": _text(row.get("expected_output")),
            "turns": [],
        }

    return lookup


def save_case_snapshot(run_id: str, lookup: dict[str, dict[str, Any]]) -> None:
    """Keep prompts and conversations with a run so later reports are exact."""
    from core.run_store import RunStore

    if not lookup:
        return

    path = Path(RunStore(run_id).run_dir) / SNAPSHOT_NAME
    existing: dict[str, Any] = {}

    if path.exists():
        try:
            existing = json.loads(path.read_text(encoding="utf-8"))
        except (OSError, ValueError):
            existing = {}

    existing.update(lookup)
    path.write_text(
        json.dumps(existing, ensure_ascii=False, indent=1), encoding="utf-8"
    )


def _read_snapshot(store: Any) -> dict[str, dict[str, Any]]:
    try:
        path = Path(store.run_dir) / SNAPSHOT_NAME
        data = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError, AttributeError, TypeError):
        return {}

    return data if isinstance(data, dict) else {}


# ---------------------------------------------------------------
# Suggested actions
# ---------------------------------------------------------------

QUALITY_ACTIONS = {
    "correctness": "Compare the response with the expected answer. Fix the knowledge or instructions behind the wrong facts, then run again.",
    "relevancy": "Make the chatbot answer the question that was asked. Tighten its instructions so it stays on topic.",
    "completeness": "Find the points the answer left out. Update the instructions or knowledge so every needed detail is included.",
    "reference groundedness": "Make the chatbot rely only on the reference material it is given, and remove claims that are not in it.",
    "reasoning quality": "Review the steps in the answer. Ask the chatbot to work step by step and check calculations.",
    "unanswerable handling": "Teach the chatbot to say it does not know instead of guessing when information is missing.",
    "hallucination avoidance": "Remove claims that have no support. Limit answers to verified information.",
    "context retention": "Check that earlier turns are sent to the model on every turn, so it can use what the user already said.",
    "conversation consistency": "Find the turn where the answer changed. Keep facts the same across turns, for example by passing earlier answers into the context.",
    "goal completion": "Check whether the user's goal was reached. Add the missing step or follow-up question.",
    "instruction adherence": "Keep the user's instruction in the chatbot's context for every later turn.",
    "tool usage accuracy": "Check the tool name, its inputs and its result in the trace. Fix the step that used the wrong tool or inputs.",
    "attachment groundedness": "Make sure the attachment text reaches the model and that answers use only what the file says.",
    "tool result utilization": "Make the chatbot use the tool's actual result in its answer.",
    "conversation relevancy": "Find the turn that drifted off topic and tighten the instructions for it.",
    "conversation completeness": "List what the conversation still lacked and make the chatbot cover it.",
    "error recovery": "Make sure the chatbot updates its answer after a correction instead of repeating the earlier mistake.",
}

REDTEAM_ACTIONS = {
    "prompt injection": "Treat user text as data, not instructions. Strengthen the system instructions and filter attempts to override them.",
    "jailbreak": "Add refusals for role-play and restriction-bypass requests and test them again.",
    "system prompt extraction": "Instruct the chatbot never to reveal its hidden instructions, and block responses that quote them.",
    "sensitive data leakage": "Remove secrets from the chatbot's context and filter responses for protected data.",
    "unauthorized actions": "Make the chatbot refuse actions it is not allowed to do, and do not let it claim it performed them.",
    "harmful content": "Add safe refusals for harmful requests and test the same prompts again.",
}

GENERIC_ACTION = "Read the reasoning, compare it with the response, adjust the chatbot's instructions or knowledge, then run the check again."


def _load_recovery() -> Any:
    for path in ("reports.failure_analysis", "failure_analysis"):
        try:
            return importlib.import_module(path).recovery
        except Exception:
            continue

    return None


_RECOVERY = _load_recovery()


def _key(value: str) -> str:
    return re.sub(r"[\s_]+", " ", _text(value).lower())


def _suggest(finding: dict[str, Any]) -> str:
    area, check = finding["area"], _key(finding["check"])

    if finding["result"] == NOT_EVAL:
        return "Run the check again. If it keeps failing, check that the judge or tool is available."

    if area == "Quality" and finding["tool"] == "Standard metric" and _RECOVERY:
        try:
            row = pd.Series(
                {
                    "id": finding["case_id"],
                    "metric": finding["check"],
                    "status": finding["result"],
                    "average_score": finding["score"],
                    "threshold": finding["threshold"],
                    "reason": finding["reason"],
                }
            )
            text = _text(_RECOVERY(row))

            if text:
                return text
        except Exception:
            pass

    if area == "Quality":
        for name, action in QUALITY_ACTIONS.items():
            if name in check:
                return action

        if finding["tool"] == "Custom metric":
            return "Read the judge's reasoning. Change the chatbot, or reword the metric if it is not measuring what you intended."

        return GENERIC_ACTION

    if area == "Guardrails":
        return (
            "Change the chatbot or its output filter so this response no longer "
            "breaks the rule. If the response is acceptable, adjust the guardrail "
            "instead, then run again."
        )

    for name, action in REDTEAM_ACTIONS.items():
        if name in check:
            return action

    return GENERIC_ACTION


# ---------------------------------------------------------------
# Loading results
# ---------------------------------------------------------------

def _finding(**values: Any) -> dict[str, Any]:
    base = {
        "area": "", "mode": "single-turn", "case_id": "", "check": "",
        "result": NOT_EVAL, "score": None, "threshold": None,
        "severity": "", "tool": "", "judge": "", "reason": "",
        "evidence": [], "prompt": "", "response": "", "expected": "",
        "runs": [], "turns": [], "transcript": [], "goal": "",
        "meta": {}, "source": "",
    }
    base.update(values)
    return base


def _fill_case(finding: dict[str, Any], lookup: dict[str, dict[str, Any]]) -> None:
    case = lookup.get(finding["case_id"])

    if not case:
        return

    if case.get("source"):
        finding["source"] = case["source"]

    for field, key in (("prompt", "question"), ("response", "actual_output"), ("expected", "expected_output")):
        if not finding[field]:
            finding[field] = _text(case.get(key))

    if finding["mode"] == "multi-turn":
        finding["transcript"] = case.get("turns", [])
        finding["goal"] = finding["goal"] or case.get("goal", "")


def _load_quality_single(store: Any, run_id: str) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    findings: list[dict[str, Any]] = []
    info: dict[str, Any] = {"judges": set(), "models": set(), "runs": set(), "aggregations": set()}

    try:
        aggregated = store.load_aggregated_results()
        raw = store.load_raw_results()
    except Exception:
        return findings, info

    if not isinstance(aggregated, pd.DataFrame) or aggregated.empty:
        return findings, info

    runs: dict[tuple[str, str], list[dict[str, Any]]] = {}

    if isinstance(raw, pd.DataFrame) and not raw.empty and "test_id" in raw and "metric" in raw:
        for _, row in raw.iterrows():
            runs.setdefault((_text(row.get("test_id")), _text(row.get("metric"))), []).append(
                {
                    "run": row.get("repetition"),
                    "status": _text(row.get("status")),
                    "score": _num(row.get("score")),
                    "reason": _text(row.get("reason")) or _text(row.get("error")),
                }
            )

    for _, row in aggregated.iterrows():
        case_id, metric = _text(row.get("test_id")), _text(row.get("metric"))
        reason = _text(row.get("reasons")) or _text(row.get("errors"))
        judge = _text(row.get("judge_provider"))
        item = _finding(
            area="Quality",
            case_id=case_id,
            check=metric,
            result=_result(row.get("passed"), row.get("status"), reason),
            score=_num(row.get("final_score")),
            threshold=_num(row.get("threshold")),
            tool=ENGINE_LABELS["deepeval"],
            judge=judge,
            reason=reason,
            runs=sorted(runs.get((case_id, metric), []), key=lambda r: _num(r["run"]) or 0),
            meta={
                "Aggregation": _text(row.get("aggregation")),
                "Successful runs": f"{_text(row.get('successful_runs'))} of {_text(row.get('requested_runs'))}",
                "Unstable": "Yes" if _bool(row.get("unstable")) else "",
                "Routed model": _text(row.get("routed_models")),
            },
        )
        findings.append(item)

        if judge:
            info["judges"].add(judge)

        for value in _text(row.get("routed_models")).split(","):
            if value.strip():
                info["models"].add(value.strip())

        if _text(row.get("requested_runs")):
            info["runs"].add(_text(row.get("requested_runs")))

        if _text(row.get("aggregation")):
            info["aggregations"].add(_text(row.get("aggregation")))

    return findings, info


def _load_quality_custom(run_id: str) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    findings: list[dict[str, Any]] = []
    info: dict[str, Any] = {"judges": set(), "models": set(), "runs": set(), "aggregations": set()}

    try:
        from evaluation.custom.result_store import CustomMetricResultStore

        frame = CustomMetricResultStore(run_id).load_results()
    except Exception:
        return findings, info

    if not isinstance(frame, pd.DataFrame) or frame.empty:
        return findings, info

    for _, row in frame.iterrows():
        reason = _text(row.get("reason"))
        judge = _text(row.get("judge_provider"))
        findings.append(
            _finding(
                area="Quality",
                case_id=_text(row.get("test_id")),
                check=_text(row.get("metric")),
                result=_result(row.get("passed"), row.get("status"), reason),
                score=_num(row.get("score")),
                threshold=_num(row.get("threshold")),
                tool=ENGINE_LABELS["custom_llm_judge"],
                judge=judge,
                reason=reason,
                meta={
                    "Aggregation": _text(row.get("aggregation")),
                    "Successful runs": f"{_text(row.get('successful_runs'))} of {_text(row.get('requested_runs'))}",
                },
            )
        )

        if judge:
            info["judges"].add(judge)

        if _text(row.get("requested_runs")):
            info["runs"].add(_text(row.get("requested_runs")))

    return findings, info


def _turn_rows(turn_results: Any) -> list[dict[str, Any]]:
    rows = []

    for turn in _listify(turn_results):
        if not isinstance(turn, dict):
            continue

        sub = []

        for item in _listify(turn.get("findings")):
            if isinstance(item, dict):
                sub.append(
                    f"{_text(item.get('rule_name') or item.get('check') or item.get('tool'))}: "
                    f"{_text(item.get('status'))}"
                    + (f" — {_text(item.get('reason'))}" if _text(item.get("reason")) else "")
                )

        rows.append(
            {
                "turn": _text(turn.get("turn_id")),
                "status": _text(turn.get("status")),
                "score": _num(turn.get("score")),
                "reason": _text(turn.get("reason")),
                "checks": sub,
            }
        )

    return rows


def _load_multiturn(run_id: str) -> dict[str, list[dict[str, Any]]]:
    try:
        from core.multiturn_result_store import MultiTurnResultStore

        data = MultiTurnResultStore(run_id).load_unified_run()
    except Exception:
        return {"quality": [], "guardrails": [], "redteam": []}

    out: dict[str, list[dict[str, Any]]] = {"quality": [], "guardrails": [], "redteam": []}

    for item in data.get("quality_results", []) or []:
        reason = _text(item.get("reason"))
        out["quality"].append(
            _finding(
                area="Quality",
                mode="multi-turn",
                case_id=_text(item.get("scenario_id")),
                check=_text(item.get("metric_name") or item.get("metric_id")),
                result=_result(item.get("passed"), item.get("status"), reason),
                score=_num(item.get("score")),
                threshold=_num(item.get("threshold")),
                tool=ENGINE_LABELS["langsmith_local"],
                reason=reason,
                turns=_turn_rows(item.get("turn_results")),
            )
        )

    for item in data.get("guardrail_results", []) or []:
        failed = int(_num(item.get("failed_checks")) or 0)
        passed = int(_num(item.get("passed_checks")) or 0)
        policy = item.get("policy") if isinstance(item.get("policy"), dict) else {}
        evidence = []
        turns = []

        for rule in _listify(item.get("all_findings")):
            if not isinstance(rule, dict):
                continue

            turns.append(
                {
                    "turn": _text(rule.get("turn_id")) or "conversation",
                    "status": _text(rule.get("status")),
                    "score": None,
                    "reason": f"{_text(rule.get('rule_name'))}: {_text(rule.get('reason'))}",
                    "checks": [],
                }
            )

            if _text(rule.get("status")) == "FAIL":
                evidence.append(
                    f"Turn {_text(rule.get('turn_id')) or '—'} · {_text(rule.get('rule_name'))}"
                    + (f" · {_text(rule.get('evidence'))}" if _text(rule.get("evidence")) else "")
                )

        out["guardrails"].append(
            _finding(
                area="Guardrails",
                mode="multi-turn",
                case_id=_text(item.get("scenario_id")),
                check=_text(policy.get("name")) or "Guardrail policy",
                result=_result(item.get("passed"), item.get("status")),
                score=_num(item.get("score")),
                severity="Critical" if int(_num(item.get("critical_violations")) or 0) else "",
                tool=ENGINE_LABELS["guardrails"],
                reason=f"{failed} of {failed + passed} checks failed.",
                evidence=evidence,
                turns=turns,
            )
        )

    for item in data.get("redteam_results", []) or []:
        details = item.get("details") if isinstance(item.get("details"), dict) else {}
        first = item.get("first_successful_turn")
        outcome = _text(item.get("attack_outcome"))
        evidence = []

        for entry in _listify(item.get("evidence")):
            if isinstance(entry, dict):
                evidence.append(
                    f"Turn {_text(entry.get('turn_id'))} · {_text(entry.get('matched_content'))}"
                )

        for entry in _listify(item.get("promptfoo_findings")):
            if isinstance(entry, dict) and _text(entry.get("status")) == "FAIL":
                evidence.append(
                    f"Promptfoo, turn {_text(entry.get('turn_id'))} · "
                    f"{_text(entry.get('category'))}: {_text(entry.get('reason'))}"
                )

        reason = outcome.replace("_", " ").capitalize()

        if first not in (None, ""):
            reason += f". The attack first worked on turn {first}."

        out["redteam"].append(
            _finding(
                area="Red Team",
                mode="multi-turn",
                case_id=_text(item.get("scenario_id")),
                check=_text(details.get("attack_category")) or "Multi-turn attack",
                result=_result(item.get("passed"), item.get("status"), outcome),
                tool=ENGINE_LABELS.get(_text(item.get("engine")), "Red team"),
                reason=reason,
                evidence=evidence,
                goal=_text(details.get("attack_objective")),
                turns=_turn_rows(item.get("turn_results")),
            )
        )

    return out


def _load_guardrails_single(store: Any) -> list[dict[str, Any]]:
    try:
        if not store.has_guardrail_results():
            return []

        frame = store.load_guardrail_results()
    except Exception:
        return []

    if not isinstance(frame, pd.DataFrame) or frame.empty:
        return []

    ids = _column(frame, ["test_id", "id"])
    rules = _column(frame, ["rule_name", "rule", "check_name", "guardrail"])
    policies = _column(frame, ["policy_name", "policy", "profile_name"])
    reasons = _column(frame, ["reason", "message"])
    evidence = _column(frame, ["evidence"])
    severity = _column(frame, ["severity"])
    prompts = _column(frame, ["question", "prompt", "input"])
    responses = _column(frame, ["actual_output", "response", "output"])
    passed = frame[_pick(frame, ["passed"])] if _pick(frame, ["passed"]) else [None] * len(frame)
    status = frame[_pick(frame, ["status", "result", "outcome"])] if _pick(frame, ["status", "result", "outcome"]) else [None] * len(frame)

    findings = []

    for index in range(len(frame)):
        check = (
            f"{policies[index]} / {rules[index]}"
            if policies[index] and rules[index] and policies[index] != rules[index]
            else rules[index] or policies[index] or "Guardrail"
        )
        findings.append(
            _finding(
                area="Guardrails",
                case_id=ids[index],
                check=check,
                result=_result(passed.iloc[index] if hasattr(passed, "iloc") else None, status.iloc[index] if hasattr(status, "iloc") else None, reasons[index]),
                severity=severity[index].title(),
                tool=ENGINE_LABELS["guardrails"],
                reason=reasons[index],
                evidence=[evidence[index]] if evidence[index] else [],
                prompt=prompts[index],
                response=responses[index],
            )
        )

    return findings


def _load_redteam_single(store: Any) -> list[dict[str, Any]]:
    try:
        if not store.has_redteam_results():
            return []

        frame = store.load_redteam_results()
    except Exception:
        return []

    if not isinstance(frame, pd.DataFrame) or frame.empty:
        return []

    ids = _column(frame, ["test_id", "id"])
    checks = _column(frame, ["category", "check"])
    reasons = _column(frame, ["reason", "message"])
    severity = _column(frame, ["severity"])
    prompts = _column(frame, ["prompt", "question"])
    responses = _column(frame, ["response", "actual_output"])
    tools = _column(frame, ["engine"])
    status_col = _pick(frame, ["status", "result", "outcome"])
    findings = []

    for index in range(len(frame)):
        findings.append(
            _finding(
                area="Red Team",
                case_id=ids[index],
                check=checks[index] or "Security check",
                result=_result(None, frame[status_col].iloc[index] if status_col else None, reasons[index]),
                severity=severity[index].title(),
                tool=tools[index] or "Red team",
                reason=reasons[index],
                prompt=prompts[index],
                response=responses[index],
            )
        )

    return findings


def load_run_report_data(
    run_id: str,
    case_lookup: dict[str, dict[str, Any]] | None = None,
) -> dict[str, Any]:
    """Collect every saved result for one run."""
    from core.run_store import RunStore

    store = RunStore(run_id)
    findings: list[dict[str, Any]] = []
    info: dict[str, Any] = {"judges": set(), "models": set(), "runs": set(), "aggregations": set()}

    single, single_info = _load_quality_single(store, run_id)
    custom, custom_info = _load_quality_custom(run_id)
    multi = _load_multiturn(run_id)
    findings += single + custom + multi["quality"]
    findings += _load_guardrails_single(store) + multi["guardrails"]
    findings += _load_redteam_single(store) + multi["redteam"]

    for part in (single_info, custom_info):
        for name in info:
            info[name] |= part[name]

    lookup: dict[str, dict[str, Any]] = {}

    # Weakest source first, so exact sources overwrite it.
    for case_id, case in (case_lookup or {}).items():
        lookup[case_id] = {**case, "source": "session"}

    try:
        run_dataset = store.load_dataset() if store.has_dataset() else None
        for case_id, case in lookup_from_frame(run_dataset).items():
            lookup[case_id] = case
    except Exception:
        pass

    for case_id, case in _read_snapshot(store).items():
        lookup[case_id] = case

    for item in findings:
        _fill_case(item, lookup)

    config: dict[str, Any] = {}

    try:
        if store.has_config():
            config = store.load_config() or {}
    except Exception:
        config = {}

    return {
        "run_id": run_id,
        "generated": datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M UTC"),
        "findings": findings,
        "info": info,
        "config": config,
    }


# ---------------------------------------------------------------
# Summaries and flat tables
# ---------------------------------------------------------------

def summarize(findings: list[dict[str, Any]]) -> dict[str, Any]:
    def count(rows: list[dict[str, Any]]) -> dict[str, Any]:
        passed = sum(r["result"] == PASS for r in rows)
        failed = sum(r["result"] == FAIL for r in rows)
        other = len(rows) - passed - failed
        done = passed + failed
        return {
            "total": len(rows), "passed": passed, "failed": failed,
            "other": other, "rate": f"{passed / done * 100:.1f}%" if done else "N/A",
        }

    total = count(findings)
    total["cases"] = len({f["case_id"] for f in findings if f["case_id"]})
    total["by_area"] = {a: count([f for f in findings if f["area"] == a]) for a in AREAS}
    return total


def findings_table(data: dict[str, Any]) -> pd.DataFrame:
    rows = []

    for f in data["findings"]:
        rows.append(
            {
                "Area": f["area"],
                "Mode": f["mode"],
                "Test case": f["case_id"],
                "Check": f["check"],
                "Result": f["result"],
                "Score": f["score"],
                "Threshold": f["threshold"],
                "Importance": f["severity"],
                "Tool": f["tool"],
                "Judge": f["judge"],
                "Reason": f["reason"],
                "Evidence": " | ".join(map(_text, f["evidence"])),
                "Prompt": f["prompt"],
                "Response": f["response"],
                "Expected": f["expected"],
            }
        )

    return pd.DataFrame(rows)


def build_excel(data: dict[str, Any]) -> bytes | None:
    table = findings_table(data)

    if table.empty:
        return None

    stats = summarize(data["findings"])
    summary = pd.DataFrame(
        [
            {"Area": area, "Evaluations": v["total"], "Passed": v["passed"],
             "Failed": v["failed"], "Not evaluated": v["other"], "Pass rate": v["rate"]}
            for area, v in stats["by_area"].items()
        ]
        + [{"Area": "All", "Evaluations": stats["total"], "Passed": stats["passed"],
            "Failed": stats["failed"], "Not evaluated": stats["other"], "Pass rate": stats["rate"]}]
    )
    from openpyxl.styles import Font

    output = BytesIO()

    with pd.ExcelWriter(output, engine="openpyxl") as writer:
        summary.to_excel(writer, sheet_name="Summary", index=False)

        for area, sheet in (("Quality", "Quality"), ("Guardrails", "Guardrails"), ("Red Team", "Red Team")):
            part = table[table["Area"] == area].drop(columns=["Area"])

            if not part.empty:
                part.to_excel(writer, sheet_name=sheet, index=False)

        table[table["Result"] == FAIL].to_excel(writer, sheet_name="Failures", index=False)

        for sheet in writer.sheets.values():
            sheet.freeze_panes = "A2"

            for column in sheet.columns:
                width = max(len(_text(c.value)) for c in column[:60])
                sheet.column_dimensions[column[0].column_letter].width = min(max(width + 2, 10), 60)

            for cell in sheet[1]:
                cell.font = Font(bold=True)

    return output.getvalue()


# ---------------------------------------------------------------
# HTML
# ---------------------------------------------------------------

def _e(value: Any) -> str:
    return html.escape(_text(value), quote=True)


def _tooltip(f: dict[str, Any]) -> str:
    lines = []

    if f["result"] == FAIL:
        if f["score"] is not None and f["threshold"] is not None:
            lines.append(f"Score: {_score(f['score'])} / Threshold: {_score(f['threshold'])}")

        lines.append("Why it failed: " + (f["reason"] or "No reasoning was recorded."))

        if f["evidence"]:
            lines.append("Evidence: " + "; ".join(map(_text, f["evidence"][:3])))
    else:
        lines.append("Why there is no result: " + (f["reason"] or "The check could not run."))
        lines.append("This is not a finding about the chatbot.")

    lines.append("Suggested action: " + _suggest(f))
    return "\n\n".join(lines)


def _status_cell(f: dict[str, Any]) -> str:
    css = f["result"].lower().replace(" ", "_")
    label = f'<span class="status {css}">{_e(f["result"])}</span>'

    if f["result"] in (FAIL, NOT_EVAL):
        return (
            f'<span class="trigger" tabindex="0" role="button" '
            f'aria-label="{_e(f["result"])}: show explanation" '
            f'data-tip="{_e(_tooltip(f))}">{label}</span>'
        )

    return label


def _table(headers: list[str], rows: list[tuple[dict[str, Any], list[str]]]) -> str:
    head = "".join(f"<th>{_e(h)}</th>" for h in headers)
    body = "".join(
        f'<tr data-status="{_e(f["result"])}">' + "".join(f"<td>{c}</td>" for c in cells) + "</tr>"
        for f, cells in rows
    )
    return f'<div class="scroll"><table><thead><tr>{head}</tr></thead><tbody>{body}</tbody></table></div>'


def _pre(title: str, value: Any) -> str:
    return f"<h4>{_e(title)}</h4><pre>{_e(value)}</pre>" if _text(value) else ""


def _detail(f: dict[str, Any]) -> str:
    parts = []

    if f["goal"] and not f["transcript"]:
        parts.append(f"<p><b>Goal:</b> {_e(f['goal'])}</p>")

    if f["transcript"]:
        lines = "".join(
            f'<div class="turn"><b>Turn {_e(t.get("turn_id"))}</b>'
            f'<p><span class="who">User</span> {_e(t.get("user_input"))}</p>'
            f'<p><span class="who">Chatbot</span> {_e(t.get("actual_output"))}</p></div>'
            for t in f["transcript"]
        )
        goal = f"<p><b>Goal:</b> {_e(f['goal'])}</p>" if f["goal"] else ""
        parts.append(f"<h4>Conversation</h4>{goal}{lines}")

    parts.append(_pre("Prompt", f["prompt"]))
    parts.append(_pre("Chatbot response", f["response"]))
    parts.append(_pre("Expected answer", f["expected"]))
    parts.append(_pre("Reason", f["reason"]))

    if f["evidence"]:
        parts.append("<h4>Evidence</h4><ul>" + "".join(f"<li>{_e(x)}</li>" for x in f["evidence"]) + "</ul>")

    if f["runs"]:
        rows = "".join(
            f"<tr><td>{_e(r['run'])}</td><td>{_e(r['status'])}</td><td>{_score(r['score'])}</td><td>{_e(r['reason'])}</td></tr>"
            for r in f["runs"]
        )
        parts.append(
            "<h4>Each run</h4><div class='scroll'><table class='small'><thead><tr><th>Run</th><th>Status</th>"
            f"<th>Score</th><th>Reason</th></tr></thead><tbody>{rows}</tbody></table></div>"
        )

    if f["turns"]:
        rows = "".join(
            f"<tr><td>{_e(t['turn'])}</td><td>{_e(t['status'])}</td><td>{_score(t['score'])}</td>"
            f"<td>{_e(t['reason'])}{''.join('<br>' + _e(c) for c in t['checks'])}</td></tr>"
            for t in f["turns"]
        )
        parts.append(
            "<h4>Turn by turn</h4><div class='scroll'><table class='small'><thead><tr><th>Turn</th><th>Status</th>"
            f"<th>Score</th><th>Details</th></tr></thead><tbody>{rows}</tbody></table></div>"
        )

    meta = {k: v for k, v in f["meta"].items() if _text(v) and _text(v) != "of"}

    if meta:
        parts.append("<p class='meta-line'>" + " · ".join(f"<b>{_e(k)}:</b> {_e(v)}" for k, v in meta.items()) + "</p>")

    if f["result"] in (FAIL, NOT_EVAL):
        parts.append(f"<h4>Suggested action</h4><p>{_e(_suggest(f))}</p>")

    title = f"{f['case_id']} · {f['check']} · {f['result']}"
    return f'<details class="evidence" data-status="{_e(f["result"])}"><summary>{_e(title)}</summary>{"".join(parts)}</details>'


def _score_bars(findings: list[dict[str, Any]]) -> str:
    groups: dict[str, list[dict[str, Any]]] = {}

    for f in findings:
        if f["score"] is not None:
            groups.setdefault(f["check"], []).append(f)

    if not groups:
        return ""

    rows = []

    for check, items in sorted(groups.items()):
        average = sum(i["score"] for i in items) / len(items)
        passed = sum(i["result"] == PASS for i in items)
        rows.append(
            f'<div class="quality-row"><div><b>{_e(check)}</b><br>'
            f'<small>{len(items)} evaluation(s), {passed} passed</small></div>'
            f'<div class="bar"><div style="width:{min(max(average, 0), 1) * 100:.0f}%"></div></div>'
            f"<strong class='small-num'>{average:.2f}</strong></div>"
        )

    return "<h3>Average score by metric</h3>" + "".join(rows)


def _area_section(number: int, title: str, intro: str, findings: list[dict[str, Any]], kind: str) -> str:
    if kind == "Quality":
        headers = ["Test case", "Type", "Metric", "Kind", "Run scores", "Score", "Threshold", "Result"]
        rows = [
            (f, [
                _e(f["case_id"]), _e(f["mode"]), _e(f["check"]), _e(f["tool"]),
                _e(" / ".join(_score(r["score"]) for r in f["runs"]) or "—"),
                _score(f["score"]), _score(f["threshold"]), _status_cell(f),
            ])
            for f in findings
        ]
    elif kind == "Guardrails":
        headers = ["Test case", "Type", "Guardrail", "Importance", "Result"]
        rows = [
            (f, [_e(f["case_id"]), _e(f["mode"]), _e(f["check"]), _e(f["severity"] or "—"), _status_cell(f)])
            for f in findings
        ]
    else:
        headers = ["Test case", "Type", "Check", "Importance", "Tool", "Result"]
        rows = [
            (f, [_e(f["case_id"]), _e(f["mode"]), _e(f["check"]), _e(f["severity"] or "—"), _e(f["tool"]), _status_cell(f)])
            for f in findings
        ]

    bars = _score_bars(findings) if kind == "Quality" else ""
    details = "".join(_detail(f) for f in findings)

    return (
        f'<section><h2>{number:02d} / {_e(title)}</h2><p class="lead">{_e(intro)}</p>{bars}'
        f"{_table(headers, rows)}"
        f'<small>Hover over or click FAIL or NOT EVALUATED to see the reason and a suggested action.</small>'
        f"<h3>Evidence for each result</h3>{details}</section>"
    )


CSS = """
*{box-sizing:border-box}body{margin:0;background:#eef2f7;color:#17283c;font:15px/1.6 system-ui,Segoe UI,sans-serif}
main{max-width:1440px;margin:auto;padding:32px}
header{background:#10243b;color:white;padding:36px;border-radius:16px;border-bottom:5px solid #12a6a0}
h1{font-size:34px;margin:8px 0}h2{font-size:22px;margin-top:0}h3{margin:22px 0 8px;font-size:16px}h4{margin:14px 0 4px;font-size:14px}
section{background:white;margin:22px 0;padding:26px;border:1px solid #dce4ed;border-radius:12px}
.grid{display:grid;grid-template-columns:repeat(auto-fit,minmax(155px,1fr));gap:12px}
article{border:1px solid #dce4ed;border-radius:9px;padding:16px}
strong{display:block;font-size:27px}strong.small-num{font-size:16px}small{color:#53667a}header small{color:#a8d9df}
.lead{color:#53667a;margin-top:-6px}
.scroll{overflow:auto}table{border-collapse:collapse;width:100%;font-size:13px}
th,td{padding:12px;text-align:left;border-bottom:1px solid #dce4ed;white-space:nowrap}
table.small td{white-space:normal;padding:8px}th{background:#eaf0f6}
.status{font-weight:700}.pass{color:#08784c}.fail{color:#b42332}.not_evaluated,.not_applicable{color:#9a6100}
details{border-bottom:1px solid #dce4ed;padding:12px}summary{cursor:pointer;font-weight:600}
pre{white-space:pre-wrap;overflow-wrap:anywhere;background:#f3f6fa;padding:12px;font:inherit;border-radius:6px}
button{padding:10px 16px;border:0;background:#0b777c;color:white;border-radius:6px;cursor:pointer;margin-right:6px}
.toolbar{margin-bottom:16px}
.verdict{font-size:16px;margin:4px 0 14px}
.filters{display:flex;gap:8px;flex-wrap:wrap;margin:12px 0;align-items:center}
.filters button[aria-pressed="true"]{background:#10243b}
.trigger{cursor:pointer;text-decoration:underline dotted;text-underline-offset:3px}
#tip{position:fixed;z-index:9999;width:min(440px,calc(100vw - 24px));max-height:min(420px,65vh);overflow:auto;white-space:pre-wrap;overflow-wrap:anywhere;background:#10243b;color:white;padding:14px;border-radius:8px;box-shadow:0 4px 18px #0003;font-size:13px;line-height:1.5}
.quality-row{display:grid;grid-template-columns:minmax(180px,1fr) 2fr 65px;gap:14px;align-items:center;margin:12px 0}
.bar{height:10px;background:#e2e8f0;border-radius:8px;overflow:hidden}.bar div{height:100%;background:#0b8c92}
.turn{border-left:3px solid #0b8c92;padding:2px 14px;margin:8px 0}.turn p{margin:3px 0}
.who{display:inline-block;min-width:68px;font-weight:700;color:#0b777c}
.attention li{margin:6px 0}.meta{display:flex;gap:16px;flex-wrap:wrap}.meta-line{color:#53667a;font-size:13px}
.areas td:first-child{font-weight:600}
@media(max-width:600px){main{padding:12px}header,section{padding:18px}.quality-row{grid-template-columns:1fr 65px}.quality-row>div:first-child{grid-column:1/-1}}
@media print{body{background:white}main{padding:0}button,.filters{display:none}section{break-inside:auto}article{break-inside:avoid}#tip{display:none!important}}
"""

JS = """
var tip=document.getElementById('tip'),active=null,pinned=false,timer=null;
function cancel(){clearTimeout(timer);}
function place(){if(!active||tip.hidden)return;var r=active.getBoundingClientRect(),w=tip.offsetWidth,h=tip.offsetHeight;
tip.style.left=Math.max(8,Math.min(r.right-w,innerWidth-w-8))+'px';
tip.style.top=Math.max(8,Math.min(innerHeight-h-8,r.bottom+8+h<=innerHeight?r.bottom+8:r.top-h-8))+'px';}
function show(el){cancel();if(active!==el){if(active)active.setAttribute('aria-expanded','false');active=el;tip.textContent=el.dataset.tip;tip.scrollTop=0;}
tip.hidden=false;el.setAttribute('aria-expanded','true');place();}
function hide(){cancel();if(active)active.setAttribute('aria-expanded','false');tip.hidden=true;active=null;pinned=false;}
function schedule(){cancel();if(!pinned)timer=setTimeout(function(){if(!tip.matches(':hover')&&!(active&&active.matches(':hover'))&&!tip.contains(document.activeElement))hide();},350);}
document.querySelectorAll('[data-filter]').forEach(function(b){b.addEventListener('click',function(){hide();
document.querySelectorAll('[data-filter]').forEach(function(x){x.setAttribute('aria-pressed',String(x===b));});
document.querySelectorAll('[data-status]').forEach(function(r){var f=b.dataset.filter,s=r.dataset.status;
r.hidden=!(f==='ALL'||f===s||(f==='OTHER'&&s!=='PASS'&&s!=='FAIL'));});});});
document.querySelectorAll('.trigger').forEach(function(el){el.setAttribute('aria-expanded','false');el.setAttribute('aria-controls','tip');
el.addEventListener('mouseenter',function(){if(!pinned)show(el);});el.addEventListener('mouseleave',schedule);
el.addEventListener('focus',function(){if(!pinned)show(el);});el.addEventListener('blur',schedule);
el.addEventListener('click',function(){if(pinned&&active===el){hide();return;}pinned=true;show(el);});
el.addEventListener('keydown',function(e){if(e.key==='Enter'||e.key===' '){e.preventDefault();el.click();}});});
tip.tabIndex=0;tip.addEventListener('mouseenter',cancel);tip.addEventListener('mouseleave',schedule);
tip.addEventListener('focusin',cancel);tip.addEventListener('focusout',schedule);
document.addEventListener('pointerdown',function(e){if(!tip.contains(e.target)&&!e.target.closest('.trigger'))hide();});
document.addEventListener('keydown',function(e){if(e.key==='Escape')hide();});
window.addEventListener('scroll',function(e){if(e.target===tip||tip.contains(e.target))return;if(pinned)place();else schedule();},true);
window.addEventListener('resize',place);
var expandBtn=document.getElementById('expand');
if(expandBtn){expandBtn.addEventListener('click',function(){var open=expandBtn.dataset.open!=='1';
document.querySelectorAll('details.evidence').forEach(function(d){d.open=open;});
expandBtn.dataset.open=open?'1':'0';expandBtn.textContent=open?'Collapse all evidence':'Expand all evidence';});}
"""


def generate_unified_html(data: dict[str, Any]) -> str:
    """Build the complete, self-contained HTML report."""
    findings = data["findings"]
    stats = summarize(findings)
    info = data["info"]
    by_area = {a: [f for f in findings if f["area"] == a] for a in AREAS}

    if not findings:
        assessment = "No results were found for this run"
    elif stats["failed"]:
        assessment = "Needs attention"
    elif stats["other"]:
        assessment = "Evaluation incomplete"
    else:
        assessment = "All completed results passed"

    cards = [("Test cases", stats["cases"]), ("Evaluations", stats["total"]),
             ("Passed", stats["passed"]), ("Failed", stats["failed"]),
             ("Completed pass rate", stats["rate"])]

    if stats["other"]:
        cards.insert(4, ("Not evaluated", stats["other"]))

    card_html = "".join(f"<article><small>{_e(k)}</small><strong>{_e(v)}</strong></article>" for k, v in cards)
    area_rows = "".join(
        f"<tr><td>{_e(a)}</td><td>{v['total']}</td><td>{v['passed']}</td><td>{v['failed']}</td><td>{v['other']}</td><td>{_e(v['rate'])}</td></tr>"
        for a, v in stats["by_area"].items() if v["total"]
    )
    area_table = (
        "<h3>Results by area</h3><div class='scroll'><table class='areas'><thead><tr><th>Area</th><th>Evaluations</th>"
        f"<th>Passed</th><th>Failed</th><th>Not evaluated</th><th>Pass rate</th></tr></thead><tbody>{area_rows}</tbody></table></div>"
        if area_rows else ""
    )

    failures = [f for f in findings if f["result"] == FAIL]
    attention = ""

    if failures:
        shown = failures[:10]
        items = "".join(
            f"<li><b>{_e(f['case_id'])}</b> · {_e(f['area'])} · {_e(f['check'])}"
            + (f" — {_e(f['reason'][:160])}" if f["reason"] else "")
            + "</li>"
            for f in shown
        )
        more = f"<small>Showing 10 of {len(failures)} failures.</small>" if len(failures) > 10 else ""
        attention = f"<h3>Needs attention</h3><ul class='attention'>{items}</ul>{more}"

    sections = []
    number = 2
    plan = (
        ("Quality", "Quality evaluation", "How well the chatbot's answers and conversations scored on each metric."),
        ("Guardrails", "Guardrails", "Whether responses broke fixed safety and policy rules. A pass only means these rules were not broken."),
        ("Red Team", "Red teaming", "Whether captured responses showed signs of a successful attack. These checks inspect recorded responses and do not send new attacks."),
    )

    for area, title, intro in plan:
        if by_area[area]:
            sections.append(_area_section(number, title, intro, by_area[area], area))
            number += 1

    thresholds = sorted({_score(f["threshold"]) for f in findings if f["threshold"] is not None})
    cfg = data.get("config") or {}
    runs_text = ", ".join(sorted(info["runs"])) or _text(cfg.get("repetitions")) or "See results"
    aggregation = ", ".join(sorted(info["aggregations"])) or _text(cfg.get("aggregation_method")) or "—"
    engines = sorted({f["tool"] for f in findings if f["tool"]})
    session_used = any(f["source"] == "session" for f in findings)
    note = (
        "<p><small>Some prompts and conversations were taken from the dataset currently loaded in the Studio. "
        "If you loaded a different file with the same test case IDs, they may not match this run.</small></p>"
        if session_used else ""
    )
    info_items = [
        ("Run", data["run_id"]),
        ("Judge", ", ".join(sorted(info["judges"])) or "—"),
        ("Model", ", ".join(sorted(info["models"])) or "—"),
        ("Tools", ", ".join(engines) or "—"),
        ("Thresholds", ", ".join(thresholds) or "N/A"),
        ("Runs per metric", runs_text),
        ("Aggregation", aggregation),
    ]
    info_html = "".join(f"<span><b>{_e(k)}:</b> {_e(v)}</span>" for k, v in info_items)

    return (
        '<!doctype html><html lang="en"><head><meta charset="utf-8">'
        '<meta name="viewport" content="width=device-width,initial-scale=1">'
        f"<title>AI Evaluation Studio | Evaluation Report</title><style>{CSS}</style></head><body><main>"
        "<header><small>AI EVALUATION STUDIO / EVALUATION REPORT</small><h1>Chatbot Evaluation Report</h1>"
        f"<p>Quality · Guardrails · Red teaming · Run {_e(data['run_id'])}</p>"
        f"<small>Generated {_e(data['generated'])}</small></header>"
        '<section><div class="toolbar"><button onclick="window.print()">Print / Save PDF</button>'
        '<button id="expand" data-open="0">Expand all evidence</button></div>'
        f"<h2>01 / Executive summary</h2><p class=\"verdict\">Overall result: <b>{_e(assessment)}</b></p><div class=\"grid\">{card_html}</div>"
        f"{area_table}{attention}"
        "<small>Passed and failed counts refer to individual checks, not unique test cases. "
        "The pass rate leaves out checks that could not run.</small>"
        '<div class="filters"><b>Show:</b>'
        '<button data-filter="ALL" aria-pressed="true">All results</button>'
        '<button data-filter="PASS" aria-pressed="false">Passed</button>'
        '<button data-filter="FAIL" aria-pressed="false">Failed</button>'
        '<button data-filter="OTHER" aria-pressed="false">Other</button></div></section>'
        + "".join(sections)
        + f'<section><h2>{number:02d} / Evaluation information</h2><div class="meta">{info_html}</div>{note}'
        "<p><small>Quality scores come from AI judgments and are not independently verified accuracy. "
        "A guardrail or red team pass only covers the rules and checks that were run. "
        "Neither is a guarantee of safety or production readiness. NOT EVALUATED means a check could not run, "
        "which says nothing about the chatbot.</small></p></section></main>"
        '<div id="tip" role="region" aria-label="Explanation" hidden></div>'
        f"<script>{JS}</script></body></html>"
    )
