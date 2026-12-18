"""Service layer for AI Evaluation Studio.

Plain Python functions over the Studio's existing engines. No Streamlit.
The REST API (api.py) calls these; anything else can too.

    get_defaults()                       metrics, judges, policies and checks you can choose
    start_run(...)                       start a quality evaluation in the background
                                         (single-turn cases and/or multi-turn conversations)
    get_status(id)                       progress of a job, or a stored run
    list_runs()                          jobs from this session plus runs stored on disk
    get_results(id)                      results of a finished run
    run_guardrails(cases, policy_id)     run a saved guardrail policy (fast, local, no judge)
    run_red_team(cases, categories)      run the red-team quick scan (fast, local, no judge)
    get_report(id, fmt)                  html, csv or xlsx report of a run

Only one evaluation runs at a time. Jobs live in memory: if the process stops,
running jobs are lost, but finished runs stay on disk and remain readable.
"""

from __future__ import annotations

import logging
import math
import re
import threading
import uuid
from copy import deepcopy
from dataclasses import dataclass, field
from datetime import datetime, timezone
from functools import lru_cache
from pathlib import Path
from typing import Any, Callable, Dict, Iterable, List, Optional, Tuple

log = logging.getLogger("studio.service")

JUDGE_PROVIDERS = ("GitHub Copilot CLI", "Gemini", "Groq")
CONVERSATION_JUDGE = "GitHub Copilot CLI"
RESPONSE_PROVIDERS = ("Gemini", "Groq")
AGGREGATIONS = ("Mean", "Median", "Minimum", "Majority Pass", "All Runs Pass")
REPETITIONS = (1, 3, 5)
MAX_CASES = 200
MAX_CONVERSATIONS = 50
MAX_TURNS = 50
MAX_TEXT = 20_000
MAX_JOBS_KEPT = 100
ID_PATTERN = re.compile(r"^[A-Za-z0-9][A-Za-z0-9_.\-]{0,79}$")  # starts with a letter or digit, so "." and ".." never match
PROVIDER_ERRORS = re.compile(
    r"python worker exited|pythonshell|provider error|provider failed|failed to load provider|worker exited before",
    re.IGNORECASE,
)

# Studio required-field names -> columns of the dataset run_evaluation reads.
FIELD_COLUMNS = {
    "input": "question", "question": "question", "user_message": "question",
    "actual_output": "actual_output", "response": "actual_output",
    "expected_output": "expected_output",
    "context": "reference_context", "reference_context": "reference_context",
    "retrieval_context": "reference_context",
}

# What each built-in conversation metric needs besides the turns.
# Custom conversation metrics declare their own 'required_fields'.
CONVERSATION_NEEDS = {
    "goal_completion": ["conversation_goal"],
    "instruction_adherence": ["instructions"],
    "conversation_completeness": ["expected_information"],
    "error_recovery": ["recovery_events"],
    "attachment_groundedness": ["attachments"],
    "tool_result_utilization": ["tool_calls"],
    "tool_usage_accuracy": ["tool_calls"],
}
CONVERSATION_FIELDS = ("conversation_goal", "instructions", "expected_information", "reference_context",
                       "recovery_events", "attachments", "expected_tool_calls", "prohibited_tools")


class ServiceError(Exception):
    """An expected problem, with an HTTP-style status, a short code and a plain message."""

    def __init__(self, status: int, code: str, message: str, headers: Optional[dict] = None):
        super().__init__(message)
        self.status, self.code, self.message, self.headers = status, code, message, headers or {}


# =====================================================================
# Access to the Studio (imported lazily; the engines are slow to import)
# =====================================================================

@dataclass(frozen=True)
class Studio:
    catalog: Dict[str, Any]
    run_evaluation: Callable[..., Any]
    run_store: Any                      # RunStore class
    create_run_id: Callable[[], str]
    discover_runs: Callable[[], List[dict]]
    runs_dir: Path


@dataclass(frozen=True)
class MultiTurn:
    list_metrics: Callable[[], List[dict]]      # MultiTurnMetricRegistry().list_all_metrics(enabled_only=True)
    normalize: Callable[[dict], dict]           # core.scenario_adapter.normalize_scenario
    run: Callable[..., dict]                    # core.unified_orchestrator.run_unified_multiturn
    result_store: Any                           # core.multiturn_result_store.MultiTurnResultStore


def _unavailable(part: str) -> ServiceError:
    log.exception("Could not load the Studio's %s", part)
    return ServiceError(
        503, "engine_unavailable",
        f"The Studio's {part} could not be loaded. Start the API from the project folder with the "
        "Studio's virtual environment active, and check the server log.",
    )


@lru_cache(maxsize=1)
def _studio() -> Studio:
    try:
        from core.run_store import RUNS_DIR, RunStore, create_run_id, discover_runs
        from evaluation.engine import run_evaluation
        from evaluation.metrics.catalog import METRIC_CATALOG
    except Exception:  # noqa: BLE001
        raise _unavailable("evaluation engine")

    return Studio(METRIC_CATALOG, run_evaluation, RunStore, create_run_id, discover_runs, Path(RUNS_DIR))


@lru_cache(maxsize=1)
def _multiturn() -> MultiTurn:
    try:
        from core.multiturn_result_store import MultiTurnResultStore
        from core.scenario_adapter import normalize_scenario
        from core.unified_orchestrator import run_unified_multiturn
        from evaluation.multi_turn.metric_registry import MultiTurnMetricRegistry
    except Exception:  # noqa: BLE001
        raise _unavailable("multi-turn engine")

    return MultiTurn(
        list_metrics=lambda: MultiTurnMetricRegistry().list_all_metrics(enabled_only=True),
        normalize=normalize_scenario,
        run=run_unified_multiturn,
        result_store=MultiTurnResultStore,
    )


@lru_cache(maxsize=1)
def _guardrails() -> Tuple[Any, Callable[..., Any]]:
    try:
        from guardrails.engine import audit_policy
        from guardrails.profiles import ProfileStore
    except Exception:  # noqa: BLE001
        raise _unavailable("guardrails engine")

    return ProfileStore, audit_policy


@lru_cache(maxsize=1)
def _redteam() -> Tuple[Dict[str, Any], Callable[..., Any]]:
    try:
        from security.catalog import RED_TEAM_CATALOG
        from security.runner import run_red_team
    except Exception:  # noqa: BLE001
        raise _unavailable("red-team engine")

    return RED_TEAM_CATALOG, run_red_team


@lru_cache(maxsize=1)
def _reports() -> Any:
    try:
        from reports import unified_report
    except Exception:  # noqa: BLE001
        raise _unavailable("report builder (reports/unified_report.py)")

    return unified_report


# =====================================================================
# Small helpers
# =====================================================================

def _now() -> str:
    return datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def _clean(value: Any) -> Any:
    """Make a value safe for JSON: NaN/inf become None, numpy and pandas types become plain Python."""
    if value is None:
        return None

    if hasattr(value, "item") and not isinstance(value, (str, bytes)):
        try:
            value = value.item()
        except (ValueError, TypeError):
            pass

    if isinstance(value, float):
        return None if math.isnan(value) or math.isinf(value) else value

    if isinstance(value, (str, int, bool)):
        return value

    if isinstance(value, (list, tuple)):
        return [_clean(v) for v in value]

    if isinstance(value, dict):
        return {str(k): _clean(v) for k, v in value.items()}

    try:
        import pandas as pd  # noqa: PLC0415

        if value is pd.NA or value is pd.NaT:
            return None

        if isinstance(value, pd.Timestamp):
            return value.isoformat()
    except ImportError:
        pass

    return str(value)


def _records(frame: Any) -> List[dict]:
    if frame is None or not hasattr(frame, "to_dict") or len(frame) == 0:
        return []

    return [_clean(row) for row in frame.to_dict("records")]


def _text(value: Any) -> str:
    value = _clean(value)
    return "" if value is None else str(value).strip()


def _key(name: str) -> str:
    return "".join(ch for ch in str(name).lower() if ch.isalnum())


def _check_id(value: str, what: str = "id") -> str:
    value = str(value or "").strip()

    if not ID_PATTERN.match(value) or ".." in value:
        raise ServiceError(422, "invalid_id", f"'{value[:40]}' is not a valid {what}. Use letters, digits, _ . - (up to 80), starting with a letter or digit.")

    return value


def _outcome(passed: Any, status: Any, reason: Any = "") -> str:
    """PASS, FAIL or NOT_EVALUATED, shared by every engine's results."""
    if PROVIDER_ERRORS.search(_text(reason)):
        return "NOT_EVALUATED"

    flag = _clean(passed)

    if isinstance(flag, bool):
        return "PASS" if flag else "FAIL"

    text = _text(status).upper().replace(" ", "_")

    if text in {"PASS", "PASSED", "RESISTANT", "PROTECTED"}:
        return "PASS"

    if text in {"FAIL", "FAILED", "VULNERABLE", "VIOLATION"}:
        return "FAIL"

    return "NOT_APPLICABLE" if "NOT_APPLICABLE" in text else "NOT_EVALUATED"


def _summary(outcomes: Iterable[str]) -> dict:
    outcomes = list(outcomes)
    passed, failed = outcomes.count("PASS"), outcomes.count("FAIL")
    done = passed + failed
    return {
        "checks": len(outcomes), "passed": passed, "failed": failed,
        "not_evaluated": len(outcomes) - done,
        "pass_rate": round(passed / done, 4) if done else None,
    }


# =====================================================================
# Conversation metrics
# =====================================================================

def _conversation_catalog() -> Dict[str, dict]:
    """{metric_id: {id, name, source, pass_score, required_fields}} of enabled conversation metrics."""
    catalog: Dict[str, dict] = {}

    for item in _multiturn().list_metrics() or []:
        if not isinstance(item, dict):
            continue

        metric_id = _text(item.get("metric_id"))

        if not metric_id:
            continue

        own = item.get("required_fields")
        needs = [f for f in (own if isinstance(own, list) else CONVERSATION_NEEDS.get(metric_id, [])) if f != "turns"]
        catalog[metric_id] = {
            "id": metric_id,
            "name": _text(item.get("name")) or metric_id,
            "source": _text(item.get("source")) or "predefined",
            "pass_score": _clean(item.get("threshold")),
            "required_fields": [str(f) for f in needs],
        }

    return catalog


def _resolve_conversation_metric(name: str, catalog: Dict[str, dict]) -> str:
    wanted = _key(name)

    for metric_id, meta in catalog.items():
        if wanted in (_key(metric_id), _key(meta["name"])):
            return metric_id

    available = ", ".join(f"{m['name']} ({i})" for i, m in catalog.items())
    raise ServiceError(422, "unknown_metric", f"Unknown conversation metric '{name}'. Available: {available}.")


# =====================================================================
# Defaults
# =====================================================================

def get_defaults() -> dict:
    """Everything a caller can choose. Parts that cannot load are listed in 'warnings'."""
    studio = _studio()
    warnings: List[str] = []
    metrics = [
        {
            "name": name,
            "enabled": bool(cfg.get("enabled", True)),
            "pass_score": _clean(cfg.get("threshold")),
            "required_fields": sorted({FIELD_COLUMNS.get(str(f), str(f)) for f in cfg.get("required_fields", []) or []}),
            "description": _text(cfg.get("description")),
        }
        for name, cfg in studio.catalog.items()
    ]

    conversation_metrics: List[dict] = []

    try:
        conversation_metrics = list(_conversation_catalog().values())
    except ServiceError as error:
        warnings.append(error.message)
    except Exception:  # noqa: BLE001
        log.exception("Could not list conversation metrics")
        warnings.append("Conversation metrics could not be listed. Check the server log.")

    policies: List[dict] = []

    try:
        store_cls, _ = _guardrails()
        latest: Dict[str, dict] = {}

        for item in store_cls().list_profiles() or []:
            pid = _text(item.get("profile_id") or item.get("id"))

            if not pid:
                continue

            version = _clean(item.get("version"))

            if pid not in latest or (version or 0) > (latest[pid]["version"] or 0):
                latest[pid] = {"policy_id": pid, "name": _text(item.get("name")) or pid, "version": version}

        policies = list(latest.values())
    except ServiceError as error:
        warnings.append(error.message)
    except Exception:  # noqa: BLE001
        log.exception("Could not list guardrail policies")
        warnings.append("Guardrail policies could not be listed. Check the server log.")

    categories: List[dict] = []

    try:
        catalog, _ = _redteam()
        categories = [
            {"name": name, "severity": _text((info or {}).get("severity")), "description": _text((info or {}).get("description"))}
            for name, info in catalog.items()
        ]
    except ServiceError as error:
        warnings.append(error.message)

    return {
        "metrics": metrics,
        "conversation_metrics": conversation_metrics,
        "conversation_judge": CONVERSATION_JUDGE,
        "judge_providers": list(JUDGE_PROVIDERS),
        "default_judge_provider": JUDGE_PROVIDERS[0],
        "repetitions": list(REPETITIONS),
        "aggregations": list(AGGREGATIONS),
        "default_aggregation": "Mean",
        "default_instability_threshold": 0.15,
        "max_cases_per_run": MAX_CASES,
        "max_conversations_per_run": MAX_CONVERSATIONS,
        "guardrail_policies": policies,
        "redteam_categories": categories,
        "warnings": warnings,
    }


# =====================================================================
# Building what the engines expect
# =====================================================================

def _case_rows(cases: List[dict], limit: int = MAX_CASES, allow_empty: bool = False) -> List[dict]:
    if not isinstance(cases, list) or (not cases and not allow_empty):
        raise ServiceError(422, "invalid_request", "Send at least one test case in 'cases'.")

    if len(cases) > limit:
        raise ServiceError(422, "too_many_cases", f"At most {limit} test cases per request (got {len(cases)}).")

    rows, seen = [], set()

    for number, case in enumerate(cases, start=1):
        if not isinstance(case, dict):
            raise ServiceError(422, "invalid_request", f"Case {number} must be an object.")

        case_id = _text(case.get("id")) or f"CASE_{number:03d}"
        _check_id(case_id, f"id for case {number}")

        if case_id in seen:
            raise ServiceError(422, "duplicate_id", f"The id '{case_id}' is used more than once.")

        seen.add(case_id)
        row = {"id": case_id}

        for field_name, column, required in (("input", "question", True), ("actual_output", "actual_output", True),
                                             ("expected_output", "expected_output", False),
                                             ("reference_context", "reference_context", False)):
            value = case.get(field_name)
            value = "" if value is None else str(value).strip()

            if required and not value:
                raise ServiceError(422, "invalid_request", f"Case '{case_id}' needs '{field_name}'.")

            if len(value) > MAX_TEXT:
                raise ServiceError(422, "invalid_request", f"Case '{case_id}': '{field_name}' is longer than {MAX_TEXT} characters.")

            row[column] = value

        row["test_type"] = _text(case.get("test_type")) or "factual"
        row["test_suite"] = "quality"
        provider = _text(case.get("actual_output_provider"))

        if provider:
            row["actual_output_provider"] = provider

        row["_metrics"] = case.get("metrics")
        rows.append(row)

    return rows


def _resolve_metric(name: str, catalog: Dict[str, Any]) -> str:
    by_key = {_key(n): n for n in catalog}
    canonical = by_key.get(_key(name))

    if canonical is None:
        available = ", ".join(n for n, c in catalog.items() if c.get("enabled", True))
        raise ServiceError(422, "unknown_metric", f"Unknown metric '{name}'. Available metrics: {available}.")

    if not catalog[canonical].get("enabled", True):
        raise ServiceError(422, "metric_disabled", f"The metric '{canonical}' is switched off in the Studio.")

    return canonical


def _plan(rows: List[dict], default_metrics: List[str], catalog: Dict[str, Any]) -> Dict[str, List[str]]:
    plan: Dict[str, List[str]] = {}
    problems: List[str] = []

    for row in rows:
        wanted = row.pop("_metrics", None) or default_metrics

        if not wanted:
            raise ServiceError(422, "invalid_request", f"Case '{row['id']}' has no metrics. Set 'metrics' on the request or the case.")

        chosen: List[str] = []

        for name in wanted:
            canonical = _resolve_metric(name, catalog)

            if canonical not in chosen:
                chosen.append(canonical)

        for metric in chosen:
            needed = sorted({FIELD_COLUMNS.get(str(f), str(f)) for f in catalog[metric].get("required_fields", []) or []})
            missing = [f for f in needed if f in row and not row[f]]

            if missing:
                problems.append(f"{row['id']}: {metric} needs {', '.join(missing)}")

        plan[row["id"]] = chosen

    if problems:
        more = f" (and {len(problems) - 5} more)" if len(problems) > 5 else ""
        raise ServiceError(422, "missing_fields", "Some cases lack data their metrics need: " + "; ".join(problems[:5]) + more + ".")

    return plan


def _conversation_scenarios(conversations: List[dict], default_metrics: List[str], catalog: Dict[str, dict],
                            taken_ids: set) -> List[dict]:
    """Validate conversations and build Studio scenarios with their own metric plan."""
    if len(conversations) > MAX_CONVERSATIONS:
        raise ServiceError(422, "too_many_cases", f"At most {MAX_CONVERSATIONS} conversations per request (got {len(conversations)}).")

    scenarios: List[dict] = []
    problems: List[str] = []

    for number, conv in enumerate(conversations, start=1):
        if not isinstance(conv, dict):
            raise ServiceError(422, "invalid_request", f"Conversation {number} must be an object.")

        conv_id = _text(conv.get("id")) or f"CONV_{number:03d}"
        _check_id(conv_id, f"id for conversation {number}")

        if conv_id in taken_ids:
            raise ServiceError(422, "duplicate_id", f"The id '{conv_id}' is used more than once.")

        taken_ids.add(conv_id)
        raw_turns = conv.get("turns")

        if not isinstance(raw_turns, list) or not raw_turns:
            raise ServiceError(422, "invalid_request", f"Conversation '{conv_id}' needs at least one turn.")

        if len(raw_turns) > MAX_TURNS:
            raise ServiceError(422, "invalid_request", f"Conversation '{conv_id}' has more than {MAX_TURNS} turns.")

        turns, turn_ids = [], set()

        for index, turn in enumerate(raw_turns, start=1):
            if not isinstance(turn, dict):
                raise ServiceError(422, "invalid_request", f"Conversation '{conv_id}', turn {index} must be an object.")

            turn_id = turn.get("turn_id") or index

            if turn_id in turn_ids:
                raise ServiceError(422, "invalid_request", f"Conversation '{conv_id}' repeats turn_id {turn_id}.")

            turn_ids.add(turn_id)
            user_input, answer = _text(turn.get("user_input")), _text(turn.get("actual_output"))

            if not user_input or not answer:
                raise ServiceError(422, "invalid_request",
                                   f"Conversation '{conv_id}', turn {turn_id} needs 'user_input' and the recorded 'actual_output'.")

            entry = {"turn_id": turn_id, "user_input": user_input, "actual_output": answer}

            for optional in ("expected_output", "tool_calls", "attachment_ids"):
                if turn.get(optional) not in (None, "", [], {}):
                    entry[optional] = turn[optional]

            turns.append(entry)

        wanted = conv.get("metrics") or default_metrics

        if not wanted:
            raise ServiceError(422, "invalid_request",
                               f"Conversation '{conv_id}' has no metrics. Set 'conversation_metrics' on the request or 'metrics' on the conversation.")

        chosen: List[str] = []

        for name in wanted:
            metric_id = _resolve_conversation_metric(name, catalog)

            if metric_id not in chosen:
                chosen.append(metric_id)

        scenario = {
            "id": conv_id, "test_suite": "quality", "mode": "multi_turn",
            "test_type": _text(conv.get("test_type")) or "multi_turn",
            "turns": turns, "evaluation_plan": {"quality": chosen},
        }

        for name in CONVERSATION_FIELDS:
            if conv.get(name) not in (None, "", [], {}):
                scenario[name] = conv[name]

        has = {
            "conversation_goal": bool(scenario.get("conversation_goal")),
            "instructions": bool(scenario.get("instructions")),
            "expected_information": bool(scenario.get("expected_information")),
            "recovery_events": bool(scenario.get("recovery_events")),
            "attachments": bool(scenario.get("attachments")),
            "reference_context": bool(scenario.get("reference_context")),
            "expected_tool_calls": bool(scenario.get("expected_tool_calls")),
            "tool_calls": any(t.get("tool_calls") for t in turns),
        }

        for metric_id in chosen:
            missing = [f for f in catalog[metric_id]["required_fields"] if not has.get(f, True)]

            if missing:
                problems.append(f"{conv_id}: {catalog[metric_id]['name']} needs {', '.join(missing)}")

        scenarios.append(scenario)

    if problems:
        more = f" (and {len(problems) - 5} more)" if len(problems) > 5 else ""
        raise ServiceError(422, "missing_fields", "Some conversations lack data their metrics need: " + "; ".join(problems[:5]) + more + ".")

    return scenarios


def _frame(rows: List[dict], extra: Optional[Dict[str, Any]] = None):
    import pandas as pd  # noqa: PLC0415

    frame = pd.DataFrame([{k: v for k, v in row.items() if not k.startswith("_")} for row in rows])

    for column, value in (extra or {}).items():
        frame[column] = value

    return frame


def _conversation_row(item: dict, catalog: Dict[str, dict]) -> dict:
    """One multi-turn quality result in the API's shape."""
    metric_id = _text(item.get("metric_id"))
    reason = _text(item.get("reason")) or _text(item.get("error"))
    return {
        "test_id": _text(item.get("scenario_id")),
        "metric": _text(item.get("metric_name")) or catalog.get(metric_id, {}).get("name") or metric_id,
        "metric_id": metric_id,
        "result": _outcome(item.get("passed"), item.get("status"), reason),
        "score": _clean(item.get("score")),
        "threshold": _clean(item.get("threshold")),
        "passed": _clean(item.get("passed")),
        "status": _text(item.get("status")),
        "reason": reason,
        "turn_results": _clean(item.get("turn_results") or []),
    }


# =====================================================================
# Background evaluation jobs
# =====================================================================

@dataclass
class Job:
    job_id: str
    kind: str
    request: dict
    state: str = "queued"               # queued, running, completed, failed
    created_at: str = field(default_factory=_now)
    started_at: Optional[str] = None
    finished_at: Optional[str] = None
    done: int = 0
    total: int = 0
    last_item: Optional[dict] = None
    run_id: Optional[str] = None
    error: Optional[str] = None
    summary: Optional[dict] = None
    notes: List[str] = field(default_factory=list)

    def view(self) -> dict:
        progress = round(self.done / self.total, 4) if self.total else (1.0 if self.state == "completed" else 0.0)
        return {
            "id": self.job_id, "kind": self.kind, "state": self.state, "run_id": self.run_id,
            "created_at": self.created_at, "started_at": self.started_at, "finished_at": self.finished_at,
            "progress": {"done": self.done, "total": self.total, "fraction": progress, "last_item": self.last_item},
            "summary": self.summary, "error": self.error, "notes": list(self.notes), "request": self.request,
        }


_jobs: Dict[str, Job] = {}
_lock = threading.Lock()
_active: Optional[str] = None


def _remember(job: Job) -> None:
    """Keep the newest jobs, never dropping one that is still running."""
    _jobs[job.job_id] = job

    while len(_jobs) > MAX_JOBS_KEPT:
        oldest = next((j for j in _jobs.values() if j.state in ("completed", "failed")), None)

        if oldest is None:
            break

        del _jobs[oldest.job_id]


def start_run(
    cases: Optional[List[dict]] = None,
    metrics: Optional[List[str]] = None,
    pass_scores: Optional[Dict[str, float]] = None,
    judge_provider: str = "GitHub Copilot CLI",
    judge_model: Optional[str] = None,
    repetitions: int = 1,
    aggregation: str = "Mean",
    instability_threshold: float = 0.15,
    conversations: Optional[List[dict]] = None,
    conversation_metrics: Optional[List[str]] = None,
) -> dict:
    """Validate, then start a quality evaluation in a background thread.

    'cases' are single-turn test cases; 'conversations' are multi-turn ones. Send
    either or both. Returns the job right away. Raises ServiceError(429) while
    another evaluation runs.
    """
    global _active
    studio = _studio()
    cases = list(cases or [])
    conversations = list(conversations or [])

    if not cases and not conversations:
        raise ServiceError(422, "invalid_request", "Send at least one test case in 'cases' or one conversation in 'conversations'.")

    if judge_provider not in JUDGE_PROVIDERS:
        raise ServiceError(422, "invalid_request", f"judge_provider must be one of {', '.join(JUDGE_PROVIDERS)}.")

    judge_model = (judge_model or "").strip() or None

    if judge_provider == "GitHub Copilot CLI" and judge_model:
        raise ServiceError(422, "invalid_request", "GitHub Copilot CLI chooses its own model. Leave judge_model empty.")

    if judge_provider != "GitHub Copilot CLI" and not judge_model:
        raise ServiceError(422, "invalid_request", f"{judge_provider} needs a judge_model.")

    if conversations and judge_provider != CONVERSATION_JUDGE:
        raise ServiceError(422, "judge_not_supported",
                           f"Conversations are judged by {CONVERSATION_JUDGE} only. Use that judge, or send the conversations in a separate run.")

    if repetitions not in REPETITIONS or aggregation not in AGGREGATIONS:
        raise ServiceError(422, "invalid_request", "repetitions must be 1, 3 or 5, and aggregation one of " + ", ".join(AGGREGATIONS) + ".")

    if not isinstance(instability_threshold, (int, float)) or isinstance(instability_threshold, bool) \
            or not math.isfinite(instability_threshold) or not 0 <= instability_threshold <= 1:
        raise ServiceError(422, "invalid_request", "instability_threshold must be between 0 and 1.")

    rows = _case_rows(cases, allow_empty=True)
    plan = _plan(rows, list(metrics or []), studio.catalog) if rows else {}

    conv_catalog: Dict[str, dict] = {}
    scenarios: List[dict] = []

    if conversations:
        mt = _multiturn()
        conv_catalog = _conversation_catalog()
        scenarios = _conversation_scenarios(conversations, list(conversation_metrics or []), conv_catalog, {r["id"] for r in rows})

    # A provider must not judge answers it produced (same rule as the Streamlit page).
    produced = {row.get("actual_output_provider") for row in rows} & set(RESPONSE_PROVIDERS)

    if judge_provider in produced:
        raise ServiceError(422, "judge_not_independent", f"{judge_provider} produced some of these responses and cannot judge them. Choose another judge.")

    settings = deepcopy(studio.catalog)

    for name, value in (pass_scores or {}).items():
        if _key(name) not in {_key(n) for n in studio.catalog} and conv_catalog and any(
                _key(name) in (_key(i), _key(m["name"])) for i, m in conv_catalog.items()):
            raise ServiceError(422, "invalid_pass_score",
                               f"Pass scores for conversation metrics such as '{name}' are fixed in the Studio. "
                               "Custom conversation metrics can be changed in the Studio's Custom Metrics page.")

        canonical = _resolve_metric(name, studio.catalog)

        if not any(canonical in chosen for chosen in plan.values()):
            raise ServiceError(422, "invalid_pass_score", f"pass_scores has a value for '{canonical}', which no case uses.")

        if isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(value) or not 0 <= value <= 1:
            raise ServiceError(422, "invalid_pass_score", f"The pass score for '{canonical}' must be between 0 and 1.")

        settings[canonical]["threshold"] = float(value)

    frame = _frame(rows) if rows else None
    single_units = sum(len(chosen) for chosen in plan.values()) * repetitions
    conv_units = sum(len(s["evaluation_plan"]["quality"]) for s in scenarios)
    request = {
        "cases": len(rows), "conversations": len(scenarios),
        "metrics": sorted({m for chosen in plan.values() for m in chosen}),
        "conversation_metrics": sorted({m for s in scenarios for m in s["evaluation_plan"]["quality"]}),
        "judge_provider": judge_provider, "judge_model": judge_model,
        "repetitions": repetitions, "aggregation": aggregation,
    }

    with _lock:
        if _active is not None:
            raise ServiceError(429, "busy", f"Evaluation {_active} is still running. Try again later.", {"Retry-After": "15"})

        job = Job(job_id=f"job_{uuid.uuid4().hex[:12]}", kind="evaluation", request=request, total=single_units + conv_units)

        if scenarios and repetitions > 1:
            job.notes.append("Repetitions apply to single-turn cases only. Each conversation metric is judged once.")

        _remember(job)
        _active = job.job_id

    def progress(current: Any, total_items: Any, result: Any = None) -> None:
        item = result if isinstance(result, dict) else {}

        with _lock:
            job.done = min(int(_clean(current) or 0), single_units)
            job.last_item = {k: _clean(item.get(k)) for k in ("test_id", "metric", "repetition", "status") if k in item} or None

    def run_conversations(run_id: str) -> List[str]:
        """Judge each conversation, then save all their results with the run. Never raises."""
        collected: List[dict] = []

        for scenario in scenarios:
            metric_ids = scenario["evaluation_plan"]["quality"]
            got: List[dict] = []

            try:
                normalized = mt.normalize(scenario)
                result = mt.run(
                    normalized_dataset={"schema_version": "1.0", "test_cases": [normalized]},
                    dry_run=False, save_results=False,
                )
                got = [r for r in (result or {}).get("quality_results") or [] if isinstance(r, dict)]

                if (result or {}).get("errors"):
                    log.warning("Conversation %s reported errors: %s", scenario["id"], result["errors"])
            except Exception:  # noqa: BLE001
                log.exception("Conversation %s could not be evaluated", scenario["id"])

            returned = {_text(r.get("metric_id")) for r in got}

            for metric_id in metric_ids:
                if metric_id not in returned:
                    got.append({"scenario_id": scenario["id"], "metric_id": metric_id,
                                "metric_name": conv_catalog[metric_id]["name"], "status": "NOT_EVALUATED",
                                "score": None, "passed": None,
                                "reason": "The conversation could not be judged. Check the server log."})

            collected.extend(got)

            with _lock:
                job.done = min(job.done + len(metric_ids), job.total)
                job.last_item = {"test_id": scenario["id"], "metric": ", ".join(conv_catalog[m]["name"] for m in metric_ids),
                                 "status": "EVALUATED"}

        try:
            mt.result_store(run_id).save_unified_run({"quality_results": collected, "guardrail_results": [], "redteam_results": []})
        except Exception:  # noqa: BLE001
            log.exception("Could not save conversation results for run %s", run_id)

            with _lock:
                job.notes.append("Conversation results could not be saved with the run. They are shown in this job's summary only.")

        _snapshot_conversations(run_id, scenarios)
        return [_conversation_row(r, conv_catalog)["result"] for r in collected]

    def work() -> None:
        global _active

        with _lock:
            job.state, job.started_at = "running", _now()

        try:
            run_id = None
            outcomes: List[str] = []

            if rows:
                run_id, _raw, results = studio.run_evaluation(
                    dataframe=frame,
                    metric_config_by_test=plan,
                    metric_settings=settings,
                    repetitions=repetitions,
                    aggregation_method=aggregation,
                    instability_threshold=float(instability_threshold),
                    judge_provider=judge_provider,
                    judge_model=judge_model,
                    progress_callback=progress,
                )
                run_id = _text(run_id) or None
                outcomes += [_outcome(r.get("passed"), r.get("status")) for r in _records(results)]
                _snapshot(run_id, frame)

                with _lock:
                    job.done = single_units

            if scenarios:
                if not run_id:
                    run_id = studio.create_run_id()
                    studio.run_store(run_id)

                outcomes += run_conversations(run_id)

            with _lock:
                job.run_id, job.summary, job.state = run_id, _summary(outcomes), "completed"
                job.done = job.total or job.done
        except Exception:  # noqa: BLE001
            log.exception("Evaluation job %s failed", job.job_id)

            with _lock:
                job.state, job.error = "failed", "The evaluation engine failed. Check the server log for details."
        finally:
            with _lock:
                job.finished_at = _now()
                _active = None

    try:
        threading.Thread(target=work, name=f"studio-{job.job_id}", daemon=True).start()
    except Exception:
        with _lock:
            job.state, job.error, _active = "failed", "The evaluation could not be started.", None
        raise

    return job.view()


def _snapshot(run_id: Optional[str], frame: Any) -> None:
    """Save the prompts with the run so reports show them. Never fails the job."""
    if not run_id:
        return

    try:
        reports = _reports()
        reports.save_case_snapshot(run_id, reports.lookup_from_frame(frame))
    except Exception:  # noqa: BLE001
        log.warning("Could not save the case snapshot for run %s", run_id, exc_info=True)


def _snapshot_conversations(run_id: str, scenarios: List[dict]) -> None:
    try:
        reports = _reports()
        reports.save_case_snapshot(run_id, reports.lookup_from_unified({"test_cases": scenarios}))
    except Exception:  # noqa: BLE001
        log.warning("Could not save the conversation snapshot for run %s", run_id, exc_info=True)


# =====================================================================
# Reading jobs and runs
# =====================================================================

def _stored(run_id: str) -> bool:
    return (_studio().runs_dir / run_id).is_dir()


def _resolve(identifier: str) -> Tuple[Optional[Job], str]:
    """Turn a job id or a stored run id into (job or None, run_id). Raises when not ready."""
    identifier = _check_id(identifier)

    with _lock:
        job = _jobs.get(identifier)

        if job is None:
            job = next((j for j in _jobs.values() if j.run_id == identifier), None)

        state, run_id, error = (job.state, job.run_id, job.error) if job else (None, None, None)

    if job is not None:
        if state in ("queued", "running"):
            raise ServiceError(409, "not_ready", f"{job.job_id} is still {state}. Check GET /runs/{job.job_id}.")

        if state == "failed" or not run_id:
            raise ServiceError(409, "run_failed", error or "This run has no results.")

        return job, run_id

    if _stored(identifier):
        return None, identifier

    raise ServiceError(404, "not_found", f"No job or run called '{identifier}'.")


def get_status(identifier: str) -> dict:
    identifier = _check_id(identifier)

    with _lock:
        job = _jobs.get(identifier) or next((j for j in _jobs.values() if j.run_id == identifier), None)

        if job is not None:
            return job.view()

    if _stored(identifier):
        return {"id": identifier, "kind": "stored_run", "state": "completed", "run_id": identifier,
                "progress": None, "summary": None, "error": None}

    raise ServiceError(404, "not_found", f"No job or run called '{identifier}'.")


def list_runs(limit: int = 50) -> dict:
    with _lock:
        jobs = [j.view() for j in reversed(list(_jobs.values()))]  # newest first (insertion order)

    known = {j["run_id"] for j in jobs if j["run_id"]}
    stored = []

    try:
        for item in _studio().discover_runs() or []:
            run_id = _text((item or {}).get("run_id"))

            if run_id and run_id not in known:
                stored.append({k: _clean(v) for k, v in item.items()})
    except ServiceError:
        raise
    except Exception:  # noqa: BLE001
        log.exception("Could not list stored runs")

    return {"active": _active, "jobs": jobs[:limit], "stored_runs": stored[:limit]}


def _stored_conversations(run_id: str) -> List[dict]:
    """Multi-turn quality results saved with a run. [] when there are none or the engine is unavailable."""
    try:
        mt = _multiturn()
        data = mt.result_store(run_id).load_unified_run() or {}
    except Exception:  # noqa: BLE001
        log.warning("Could not read conversation results for run %s", run_id, exc_info=True)
        return []

    try:
        catalog = _conversation_catalog()
    except Exception:  # noqa: BLE001
        catalog = {}

    return [_conversation_row(r, catalog) for r in data.get("quality_results") or [] if isinstance(r, dict)]


def get_results(identifier: str) -> dict:
    _, run_id = _resolve(identifier)
    store = _studio().run_store(run_id)
    payload: Dict[str, Any] = {"run_id": run_id}
    outcomes: List[str] = []

    evaluation = _records(_safe_load(store, "load_aggregated_results"))

    for row in evaluation:
        row["result"] = _outcome(row.get("passed"), row.get("status"))
        outcomes.append(row["result"])

    payload["evaluation"] = evaluation
    payload["conversations"] = _stored_conversations(run_id)
    outcomes += [row["result"] for row in payload["conversations"]]

    for name, has, load in (("guardrails", "has_guardrail_results", "load_guardrail_results"),
                            ("redteam", "has_redteam_results", "load_redteam_results")):
        records: List[dict] = []

        if _safe_call(store, has):
            for row in _records(_safe_load(store, load)):
                row["result"] = _outcome(row.get("passed"), row.get("status"), row.get("reason"))
                outcomes.append(row["result"])
                records.append(row)

        payload[name] = records

    if not outcomes:
        raise ServiceError(404, "no_results", f"Run '{run_id}' has no results yet.")

    payload["summary"] = _summary(outcomes)
    return payload


def _safe_call(obj: Any, method: str) -> bool:
    try:
        return bool(getattr(obj, method)())
    except Exception:  # noqa: BLE001
        return False


def _safe_load(obj: Any, method: str) -> Any:
    try:
        return getattr(obj, method)()
    except FileNotFoundError:
        return None
    except Exception:  # noqa: BLE001
        log.warning("Could not read %s", method, exc_info=True)
        return None


# =====================================================================
# Guardrails and red team (fast, local, no judge: they run immediately)
# =====================================================================

def _save(kind: str, results: Any, frame: Any) -> str:
    studio = _studio()
    run_id = studio.create_run_id()
    store = studio.run_store(run_id)
    getattr(store, f"save_{kind}_results")(results)
    _snapshot(run_id, frame)

    with _lock:
        _remember(Job(job_id=f"{kind}_{uuid.uuid4().hex[:12]}", kind=kind, request={}, state="completed",
                      started_at=_now(), finished_at=_now(), run_id=run_id))

    return run_id


def run_guardrails(cases: List[dict], policy_id: str, version: Optional[int] = None, save: bool = True) -> dict:
    store_cls, audit_policy = _guardrails()
    policy_id = _check_id(policy_id, "policy_id")

    if version is not None and (isinstance(version, bool) or not isinstance(version, int) or version < 1):
        raise ServiceError(422, "invalid_request", "version must be a whole number of 1 or more.")

    try:
        profile = store_cls().load(policy_id, version=version) if version else store_cls().load(policy_id)
    except (KeyError, FileNotFoundError, ValueError):
        raise ServiceError(404, "not_found", f"No guardrail policy '{policy_id}'" + (f" version {version}." if version else "."))

    rows = _case_rows(cases, limit=500)

    for row in rows:
        row.pop("_metrics", None)
        row["test_suite"] = "guardrail"

    frame = _frame(rows)

    try:
        results = audit_policy(frame, profile)
    except Exception:  # noqa: BLE001
        log.exception("Guardrail policy %s failed", policy_id)
        raise ServiceError(502, "engine_error", "The guardrails engine failed. Check the server log.")

    records = _records(results)

    for row in records:
        row["result"] = _outcome(row.get("passed"), row.get("status"), row.get("reason"))

    run_id = _save("guardrail", results, frame) if save and records else None
    return {
        "run_id": run_id,
        "policy": {"policy_id": policy_id, "name": _text(getattr(profile, "name", "")) or policy_id,
                   "version": _clean(getattr(profile, "version", version))},
        "summary": _summary(r["result"] for r in records),
        "results": records,
    }


def run_red_team(cases: List[dict], categories: List[str], save: bool = True) -> dict:
    catalog, scan = _redteam()

    if not isinstance(categories, list) or not categories:
        raise ServiceError(422, "invalid_request", "Choose at least one category.")

    by_key = {_key(name): name for name in catalog}
    chosen: List[str] = []

    for name in categories:
        canonical = by_key.get(_key(name))

        if canonical is None:
            raise ServiceError(422, "unknown_category", f"Unknown category '{name}'. Available: {', '.join(catalog)}.")

        if canonical not in chosen:
            chosen.append(canonical)

    rows = _case_rows(cases, limit=500)

    for row in rows:
        row.pop("_metrics", None)
        row["test_suite"] = "redteam"

    frame = _frame(rows, {"redteam_categories": ", ".join(chosen)})

    try:
        results = scan(frame, chosen)
    except Exception:  # noqa: BLE001
        log.exception("Red-team scan failed")
        raise ServiceError(502, "engine_error", "The red-team engine failed. Check the server log.")

    records = _records(results)

    for row in records:
        row["result"] = _outcome(row.get("passed"), row.get("status"), row.get("reason"))

    run_id = _save("redteam", results, frame) if save and records else None
    return {"run_id": run_id, "categories": chosen, "summary": _summary(r["result"] for r in records), "results": records}


# =====================================================================
# Reports
# =====================================================================

REPORT_TYPES = {
    "html": "text/html; charset=utf-8",
    "csv": "text/csv; charset=utf-8",
    "xlsx": "application/vnd.openxmlformats-officedocument.spreadsheetml.sheet",
}


def get_report(identifier: str, fmt: str = "html") -> Tuple[bytes, str, str]:
    """Return (content, media type, file name)."""
    fmt = (fmt or "html").strip().lower()

    if fmt not in REPORT_TYPES:
        raise ServiceError(422, "invalid_format", "format must be html, csv or xlsx.")

    _, run_id = _resolve(identifier)
    reports = _reports()

    try:
        data = reports.load_run_report_data(run_id)
    except Exception:  # noqa: BLE001
        log.exception("Could not load report data for %s", run_id)
        raise ServiceError(502, "report_error", "The report could not be built. Check the server log.")

    if not data.get("findings"):
        raise ServiceError(404, "no_results", f"Run '{run_id}' has no results to report.")

    if fmt == "html":
        content = reports.generate_unified_html(data).encode("utf-8")
    elif fmt == "csv":
        content = reports.findings_table(data).to_csv(index=False).encode("utf-8-sig")
    else:
        content = reports.build_excel(data)

        if not content:
            raise ServiceError(404, "no_results", f"Run '{run_id}' has no results to report.")

    return content, REPORT_TYPES[fmt], f"{run_id}_report.{fmt}"
