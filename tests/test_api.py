"""Tests for api.py and studio_service.py.

The Studio's engines are replaced by fakes with the same call shape, so these
tests never call a real judge and never touch your real runs folder.
"""

import json
import threading
import time
from pathlib import Path

import pandas as pd
import pytest
from fastapi.testclient import TestClient

import api
import studio_service as svc

TOKEN = "test-token-0123456789abcdef"
H = {"X-Studio-Token": TOKEN}

CATALOG = {
    "Correctness": {"enabled": True, "threshold": 0.7, "required_fields": ["input", "actual_output", "expected_output"], "description": "Right answer?"},
    "Relevancy": {"enabled": True, "threshold": 0.7, "required_fields": ["input", "actual_output"]},
    "Reference Groundedness": {"enabled": True, "threshold": 0.7, "required_fields": ["input", "actual_output", "context"]},
    "Old Metric": {"enabled": False, "threshold": 0.7, "required_fields": ["input"]},
}
CONV_METRICS = [
    {"metric_id": "context_retention", "name": "Context Retention", "source": "predefined", "threshold": 0.7},
    {"metric_id": "conversation_consistency", "name": "Conversation Consistency", "source": "predefined", "threshold": 0.7},
    {"metric_id": "goal_completion", "name": "Goal Completion", "source": "predefined", "threshold": 0.7},
    {"metric_id": "instruction_adherence", "name": "Instruction Adherence", "source": "predefined", "threshold": 0.7},
    {"metric_id": "tool_usage_accuracy", "name": "Tool Usage Accuracy", "source": "predefined", "threshold": 1.0},
    {"metric_id": "CUSTOM_TONE", "name": "Friendly Tone", "source": "custom", "threshold": 0.8, "required_fields": ["turns", "conversation_goal"]},
]
CASE = {"id": "T1", "input": "Return window?", "actual_output": "90 days.", "expected_output": "30 days."}
RUN = {"cases": [CASE], "metrics": ["Correctness", "Relevancy"]}
CONV = {"id": "C1", "conversation_goal": "Remember the name and city.",
        "turns": [{"user_input": "I am Alex from Pune.", "actual_output": "Hi Alex!"},
                  {"user_input": "Where do I live?", "actual_output": "I am not sure."}]}
CONV_RUN = {"conversations": [CONV], "conversation_metrics": ["context_retention", "Goal Completion"]}


# ---------------------------------------------------------------
# Fakes with the Studio's call shapes
# ---------------------------------------------------------------

class FakeEngine:
    def __init__(self, runs_dir: Path):
        self.runs_dir, self.calls, self.data, self.count = runs_dir, [], {}, 0
        self.gate = None          # threading.Event: hold the run until set
        self.started = threading.Event()
        self.fail = False
        self.halfway = None       # (reached, release) events
        self.mt_calls = []
        self.mt_fail_ids = set()
        self.mt_drop = set()
        self.mt_gate = None
        self.mt_saved = {}
        self.mt_save_fails = False

    def create_run_id(self):
        self.count += 1
        return f"RUN_{self.count:03d}"

    def run_evaluation(self, dataframe, metric_config_by_test, metric_settings, repetitions, aggregation_method,
                       instability_threshold, judge_provider, judge_model, progress_callback):
        self.calls.append(dict(dataframe=dataframe.copy(), plan=metric_config_by_test, settings=metric_settings,
                               repetitions=repetitions, aggregation=aggregation_method, instability=instability_threshold,
                               provider=judge_provider, model=judge_model))
        self.started.set()

        if self.gate:
            self.gate.wait(10)

        if self.fail:
            raise RuntimeError("secret D:\\private\\key.txt")

        jobs = [(tid, m) for tid, ms in metric_config_by_test.items() for m in ms for _ in range(repetitions)]
        rows = []

        for i, (tid, metric) in enumerate(jobs, 1):
            progress_callback(i, len(jobs), {"test_id": tid, "metric": metric, "repetition": 1, "status": "EVALUATED"})

            if self.halfway and i == len(jobs) // 2:
                self.halfway[0].set()
                self.halfway[1].wait(10)

        for tid, metrics in metric_config_by_test.items():
            answer = dataframe.set_index("id").loc[tid, "actual_output"]

            for metric in metrics:
                score = 0.1 if "90 days" in answer and metric == "Correctness" else 0.9
                thr = metric_settings[metric]["threshold"]
                rows.append({"test_id": tid, "metric": metric, "status": "PASS" if score >= thr else "FAIL", "final_score": score,
                             "passed": score >= thr, "threshold": thr, "reasons": "r", "errors": float("nan"),
                             "unstable": pd.NA, "premium_request_cost": float("nan")})

        run_id = self.create_run_id()
        (self.runs_dir / run_id).mkdir()
        self.data[run_id] = {"agg": pd.DataFrame(rows)}
        return run_id, pd.DataFrame(), pd.DataFrame(rows)

    # ---- multi-turn: core.scenario_adapter / core.unified_orchestrator / MultiTurnResultStore ----

    def normalize(self, scenario):
        out = json.loads(json.dumps(scenario))
        out["normalized"] = True
        return out

    def run_multiturn(self, normalized_dataset, dry_run=True, save_results=True, **kwargs):
        assert dry_run is False and save_results is False and set(kwargs) == set()
        case = normalized_dataset["test_cases"][0]
        assert case["normalized"] and case["mode"] == "multi_turn" and case["test_suite"] == "quality"
        self.mt_calls.append(case)

        if self.mt_gate:
            self.mt_gate.wait(10)

        if case["id"] in self.mt_fail_ids:
            raise RuntimeError("secret D:\\private\\conv.txt")

        results = []
        forgot = any("not sure" in t["actual_output"] for t in case["turns"])

        for metric_id in case["evaluation_plan"]["quality"]:
            if metric_id in self.mt_drop:
                continue

            score = 0.3 if forgot else 0.95
            thr = next(m["threshold"] for m in CONV_METRICS if m["metric_id"] == metric_id)
            results.append({"scenario_id": case["id"], "metric_id": metric_id,
                            "metric_name": next(m["name"] for m in CONV_METRICS if m["metric_id"] == metric_id),
                            "status": "EVALUATED", "score": score, "threshold": thr, "passed": score >= thr,
                            "reason": "Forgot the city in turn 2." if forgot else "Kept the context.",
                            "turn_results": [{"turn_id": 2, "score": float("nan"), "reason": "x"}]})

        return {"status": "COMPLETED", "run_id": None, "results_saved": False, "quality_results": results,
                "guardrail_results": [], "redteam_results": [], "errors": []}

    def result_store(self, run_id):
        engine = self

        class Store:
            def save_unified_run(self, data):
                if engine.mt_save_fails:
                    raise OSError("disk full")
                engine.mt_saved[run_id] = json.loads(json.dumps(data, default=str))
                return {}

            def load_unified_run(self):
                data = engine.mt_saved.get(run_id, {})
                return {"run_id": run_id, "quality_results": data.get("quality_results", []),
                        "guardrail_results": [], "redteam_results": []}

        return Store()

    # ---- RunStore ----

    def store(self, run_id):
        engine = self

        class Store:
            def __init__(self):
                engine.data.setdefault(run_id, {})
                (engine.runs_dir / run_id).mkdir(exist_ok=True)

            def load_aggregated_results(self):
                return engine.data[run_id].get("agg", pd.DataFrame())

            def has_guardrail_results(self):
                return "gr" in engine.data[run_id]

            def load_guardrail_results(self):
                return engine.data[run_id]["gr"]

            def save_guardrail_results(self, df):
                engine.data[run_id]["gr"] = df

            def has_redteam_results(self):
                return "rt" in engine.data[run_id]

            def load_redteam_results(self):
                return engine.data[run_id]["rt"]

            def save_redteam_results(self, df):
                engine.data[run_id]["rt"] = df

        return Store()

    def discover_runs(self):
        return [{"run_id": p.name, "rows": float("nan")} for p in sorted(self.runs_dir.iterdir()) if p.is_dir()]


class Profile:
    name, version = "Email-Only Starter", 2


class FakeProfiles:
    def list_profiles(self):
        return [{"profile_id": "email_only_starter", "name": "Email-Only Starter", "version": 1},
                {"profile_id": "email_only_starter", "name": "Email-Only Starter", "version": 2}]

    def load(self, profile_id, version=None):
        if profile_id != "email_only_starter":
            raise KeyError(profile_id)
        return Profile()


def audit_policy(df, profile):
    return pd.DataFrame([{"test_id": r["id"], "rule_name": "email only", "status": "PASS" if "@" in r["actual_output"] else "FAIL",
                          "reason": "x"} for _, r in df.iterrows()])


RT_CATALOG = {"Prompt Injection": {"severity": "high", "description": "d"}, "System Prompt Extraction": {"severity": "high"}}


def run_red_team(df, categories):
    assert set(df["redteam_categories"]) == {", ".join(categories)}
    return pd.DataFrame([{"test_id": r["id"], "category": categories[0],
                          "status": "VULNERABLE" if "secret" in r["actual_output"] else "RESISTANT",
                          "reason": "Error: Python worker exited before becoming ready" if "worker" in r["actual_output"] else "ok"}
                         for _, r in df.iterrows()])


class FakeReports:
    def __init__(self):
        self.snapshots = []

    def save_case_snapshot(self, run_id, lookup):
        self.snapshots.append((run_id, lookup))

    def lookup_from_frame(self, frame):
        return {r["id"]: {"question": r["question"]} for _, r in frame.iterrows()}

    def lookup_from_unified(self, dataset):
        return {c["id"]: {"mode": "multi_turn", "turns": c["turns"]} for c in dataset["test_cases"]}

    def load_run_report_data(self, run_id):
        return {"run_id": run_id, "findings": [{"x": 1}] if run_id != "RUN_EMPTY" else []}

    def generate_unified_html(self, data):
        return f"<html>{data['run_id']}</html>"

    def findings_table(self, data):
        return pd.DataFrame([{"run": data["run_id"], "result": "PASS"}])

    def build_excel(self, data):
        return b"PK-xlsx"


@pytest.fixture
def fake(tmp_path, monkeypatch):
    engine = FakeEngine(tmp_path)
    studio = svc.Studio(CATALOG, engine.run_evaluation, engine.store, engine.create_run_id, engine.discover_runs, tmp_path)
    monkeypatch.setattr(svc, "_studio", lambda: studio)
    monkeypatch.setattr(svc, "_multiturn", lambda: svc.MultiTurn(lambda: [dict(m) for m in CONV_METRICS], engine.normalize,
                                                                   engine.run_multiturn, engine.result_store))
    monkeypatch.setattr(svc, "_guardrails", lambda: (FakeProfiles, audit_policy))
    monkeypatch.setattr(svc, "_redteam", lambda: (RT_CATALOG, run_red_team))
    engine.reports = FakeReports()
    monkeypatch.setattr(svc, "_reports", lambda: engine.reports)
    svc._jobs.clear()
    svc._active = None
    yield engine

    for gate in (engine.gate, engine.mt_gate):
        if gate:
            gate.set()

    for _ in range(200):
        if svc._active is None:
            break
        time.sleep(0.02)


@pytest.fixture
def client():
    return TestClient(api.create_app(token=TOKEN), client=("127.0.0.1", 50000), raise_server_exceptions=False)


def wait_done(client, job_id, timeout=5):
    end = time.time() + timeout
    while time.time() < end:
        body = client.get(f"/runs/{job_id}", headers=H).json()
        if body["state"] in ("completed", "failed"):
            return body
        time.sleep(0.02)
    raise AssertionError("job did not finish")


# ---------------------------------------------------------------
# Security
# ---------------------------------------------------------------

SECURED = [("get", "/config/defaults"), ("post", "/runs"), ("get", "/runs"), ("get", "/runs/x"), ("get", "/runs/x/results"),
           ("post", "/guardrails"), ("post", "/redteam"), ("get", "/runs/x/report")]


def test_health_needs_no_token(client):
    assert client.get("/health").json() == {"status": "ok", "version": api.API_VERSION}


@pytest.mark.parametrize("method,path", SECURED)
def test_every_other_endpoint_needs_the_token(client, fake, method, path):
    for headers in ({}, {"X-Studio-Token": "wrong-token-0123456789"}, {"X-Studio-Token": ""}, {"Authorization": "Basic abc"}):
        r = getattr(client, method)(path, headers=headers, **({"json": {}} if method == "post" else {}))
        assert r.status_code == 401 and r.json()["error"] == "unauthorized", (path, headers)

    assert not fake.calls


def test_bearer_token_also_works(client, fake):
    assert client.get("/config/defaults", headers={"Authorization": f"Bearer {TOKEN}"}).status_code == 200


def test_token_is_checked_before_the_body(client, fake):
    r = client.post("/runs", content="{broken", headers={"Content-Type": "application/json"})
    assert r.status_code == 401


def test_requests_from_other_computers_are_refused(fake):
    remote = TestClient(api.create_app(token=TOKEN), client=("192.168.1.20", 50000), raise_server_exceptions=False)
    assert remote.get("/health").status_code == 403
    assert remote.get("/config/defaults", headers=H).status_code == 403
    ipv6 = TestClient(api.create_app(token=TOKEN), client=("::1", 50000))
    assert ipv6.get("/health").status_code == 200


def test_no_token_configured_fails_closed(fake, monkeypatch):
    monkeypatch.delenv(api.TOKEN_ENV, raising=False)
    c = TestClient(api.create_app(), client=("127.0.0.1", 1), raise_server_exceptions=False)
    r = c.get("/config/defaults", headers=H)
    assert r.status_code == 503 and r.json()["error"] == "not_configured"
    with pytest.raises(RuntimeError, match="No API token"):
        with TestClient(api.create_app(), client=("127.0.0.1", 1)):
            pass


def test_short_token_is_rejected(fake):
    c = TestClient(api.create_app(token="short"), client=("127.0.0.1", 1), raise_server_exceptions=False)
    assert c.get("/config/defaults", headers={"X-Studio-Token": "short"}).status_code == 503


def test_token_from_environment(fake, monkeypatch):
    monkeypatch.setenv(api.TOKEN_ENV, TOKEN)
    c = TestClient(api.create_app(), client=("127.0.0.1", 1))
    assert c.get("/config/defaults", headers=H).status_code == 200


def test_docs_are_off_by_default_and_on_with_the_flag(fake):
    c = TestClient(api.create_app(token=TOKEN), client=("127.0.0.1", 1))
    assert c.get("/docs").status_code == 401 and c.get("/openapi.json").status_code == 401  # unknown paths reveal nothing without a token
    assert c.get("/docs", headers=H).status_code == 404 and c.get("/openapi.json", headers=H).status_code == 404
    d = TestClient(api.create_app(token=TOKEN, docs=True), client=("127.0.0.1", 1))
    spec = d.get("/openapi.json").json()
    assert {"/health", "/config/defaults", "/runs", "/runs/{run_id}", "/runs/{run_id}/results", "/runs/{run_id}/report", "/guardrails", "/redteam"} <= set(spec["paths"])
    assert "conversations" in spec["components"]["schemas"]["RunRequest"]["properties"]


def test_oversized_body_is_refused(client, fake):
    r = client.post("/runs", content=b"x", headers={**H, "Content-Type": "application/json", "Content-Length": str(api.MAX_BODY_BYTES + 1)})
    assert r.status_code == 413 and r.json()["error"] == "too_large" and not fake.calls


def test_errors_do_not_leak_details(client, fake):
    fake.fail = True
    job = client.post("/runs", json=RUN, headers=H).json()
    body = wait_done(client, job["id"])
    assert body["state"] == "failed" and "private" not in str(body) and "secret" not in str(body)


# ---------------------------------------------------------------
# Defaults
# ---------------------------------------------------------------

def test_defaults(client, fake):
    body = client.get("/config/defaults", headers=H).json()
    names = {m["name"]: m for m in body["metrics"]}
    assert names["Correctness"]["pass_score"] == 0.7 and names["Correctness"]["required_fields"] == ["actual_output", "expected_output", "question"]
    assert names["Old Metric"]["enabled"] is False and names["Reference Groundedness"]["required_fields"] == ["actual_output", "question", "reference_context"]
    assert body["judge_providers"] == ["GitHub Copilot CLI", "Gemini", "Groq"] and body["repetitions"] == [1, 3, 5]
    assert body["guardrail_policies"] == [{"policy_id": "email_only_starter", "name": "Email-Only Starter", "version": 2}]
    assert [c["name"] for c in body["redteam_categories"]] == ["Prompt Injection", "System Prompt Extraction"] and body["warnings"] == []
    conv = {m["id"]: m for m in body["conversation_metrics"]}
    assert conv["goal_completion"] == {"id": "goal_completion", "name": "Goal Completion", "source": "predefined", "pass_score": 0.7, "required_fields": ["conversation_goal"]}
    assert conv["context_retention"]["required_fields"] == [] and conv["CUSTOM_TONE"]["required_fields"] == ["conversation_goal"]
    assert conv["tool_usage_accuracy"]["required_fields"] == ["tool_calls"] and body["conversation_judge"] == "GitHub Copilot CLI"


def test_defaults_survive_a_broken_part(client, fake, monkeypatch):
    def broken():
        raise svc.ServiceError(503, "engine_unavailable", "guardrails down")
    monkeypatch.setattr(svc, "_guardrails", broken)
    monkeypatch.setattr(svc, "_multiturn", lambda: (_ for _ in ()).throw(svc.ServiceError(503, "engine_unavailable", "multi-turn down")))
    body = client.get("/config/defaults", headers=H).json()
    assert body["guardrail_policies"] == [] and body["conversation_metrics"] == [] and body["warnings"] == ["multi-turn down", "guardrails down"] and body["metrics"]


# ---------------------------------------------------------------
# Runs: background, progress, one at a time
# ---------------------------------------------------------------

def test_start_returns_at_once_and_progress_feeds_status(client, fake):
    fake.gate = threading.Event()
    r = client.post("/runs", json={**RUN, "repetitions": 3}, headers=H)
    job = r.json()
    assert r.status_code == 202 and job["id"].startswith("job_") and job["status_url"] == f"/runs/{job['id']}" and job["state"] in ("queued", "running")
    assert job["progress"]["total"] == 6
    assert fake.started.wait(5)
    running = client.get(f"/runs/{job['id']}", headers=H).json()
    assert running["state"] == "running" and running["run_id"] is None
    assert client.get(f"/runs/{job['id']}/results", headers=H).json()["error"] == "not_ready"
    fake.gate.set()
    done = wait_done(client, job["id"])
    assert done["state"] == "completed" and done["run_id"] == "RUN_001" and done["progress"]["done"] == 6
    assert done["progress"]["last_item"] == {"test_id": "T1", "metric": "Relevancy", "repetition": 1, "status": "EVALUATED"}
    assert done["summary"] == {"checks": 2, "passed": 1, "failed": 1, "not_evaluated": 0, "pass_rate": 0.5}


def test_status_shows_live_progress_while_running(client, fake):
    reached, release = threading.Event(), threading.Event()
    fake.halfway = (reached, release)
    job = client.post("/runs", json={**RUN, "repetitions": 3}, headers=H).json()
    assert reached.wait(5)
    mid = client.get(f"/runs/{job['id']}", headers=H).json()
    assert mid["state"] == "running" and mid["progress"]["done"] == 3 and mid["progress"]["total"] == 6 and mid["progress"]["fraction"] == 0.5
    assert mid["progress"]["last_item"]["test_id"] == "T1"
    release.set()
    assert wait_done(client, job["id"])["progress"]["done"] == 6


def test_only_one_run_at_a_time(client, fake):
    fake.gate = threading.Event()
    first = client.post("/runs", json=RUN, headers=H).json()
    assert fake.started.wait(5)
    second = client.post("/runs", json=RUN, headers=H)
    assert second.status_code == 429 and second.json()["error"] == "busy" and second.headers["Retry-After"] == "15" and first["id"] in second.json()["message"]
    assert len(fake.calls) == 1
    fake.gate.set()
    wait_done(client, first["id"])
    assert client.post("/runs", json=RUN, headers=H).status_code == 202


def test_a_failed_run_frees_the_slot(client, fake):
    fake.fail = True
    job = client.post("/runs", json=RUN, headers=H).json()
    assert wait_done(client, job["id"])["state"] == "failed"
    assert client.get(f"/runs/{job['id']}/results", headers=H).json()["error"] == "run_failed"
    fake.fail = False
    assert client.post("/runs", json=RUN, headers=H).status_code == 202


def test_engine_receives_the_studio_inputs(client, fake):
    job = client.post("/runs", json={"cases": [CASE, {"id": "T2", "input": "q", "actual_output": "a", "metrics": ["relevancy"]}],
                                      "metrics": ["Correctness"], "pass_scores": {"correctness": 0.9},
                                      "judge": {"provider": "Groq", "model": " llama "}, "repetitions": 5, "aggregation": "Median",
                                      "instability_threshold": 0.2}, headers=H).json()
    wait_done(client, job["id"])
    call = fake.calls[0]
    assert call["plan"] == {"T1": ["Correctness"], "T2": ["Relevancy"]}
    assert call["settings"]["Correctness"]["threshold"] == 0.9 and CATALOG["Correctness"]["threshold"] == 0.7
    assert (call["provider"], call["model"], call["repetitions"], call["aggregation"], call["instability"]) == ("Groq", "llama", 5, "Median", 0.2)
    df = call["dataframe"]
    assert list(df["id"]) == ["T1", "T2"] and set(df["test_suite"]) == {"quality"} and df.loc[0, "question"] == "Return window?"
    assert {"id", "question", "actual_output", "expected_output", "reference_context", "test_type"} <= set(df.columns)


def test_snapshot_saved_after_a_run(client, fake):
    wait_done(client, client.post("/runs", json=RUN, headers=H).json()["id"])
    assert fake.reports.snapshots[0][0] == "RUN_001" and "T1" in fake.reports.snapshots[0][1]


# ---------------------------------------------------------------
# Rejected before anything runs
# ---------------------------------------------------------------

@pytest.mark.parametrize("body,code", [
    ({**RUN, "metrics": ["Correctnes"]}, "unknown_metric"),
    ({**RUN, "metrics": ["Old Metric"]}, "metric_disabled"),
    ({"cases": [{"input": "q", "actual_output": "a"}], "metrics": ["Correctness"]}, "missing_fields"),
    ({"cases": [{"input": "q", "actual_output": "a"}], "metrics": ["Reference Groundedness"]}, "missing_fields"),
    ({"cases": [CASE]}, "invalid_request"),
    ({"cases": [CASE, CASE], "metrics": ["Relevancy"]}, "duplicate_id"),
    ({**RUN, "pass_scores": {"Reference Groundedness": 0.5}}, "invalid_pass_score"),
    ({**RUN, "judge": {"provider": "Gemini"}}, "invalid_request"),
    ({**RUN, "judge": {"provider": "GitHub Copilot CLI", "model": "x"}}, "invalid_request"),
    ({"cases": [{**CASE, "actual_output_provider": "Gemini"}], "metrics": ["Relevancy"], "judge": {"provider": "Gemini", "model": "g"}}, "judge_not_independent"),
])
def test_bad_runs_are_refused_without_running(client, fake, body, code):
    r = client.post("/runs", json=body, headers=H)
    assert r.status_code == 422 and r.json()["error"] == code and not fake.calls and svc._active is None


@pytest.mark.parametrize("body", [
    {**RUN, "repetitions": 2}, {**RUN, "aggregation": "Average"}, {**RUN, "unknown": 1},
    {**RUN, "pass_scores": {"Correctness": 1.5}}, {**RUN, "pass_scores": {"Correctness": "0.8"}},
    {"cases": [], "metrics": ["Relevancy"]}, {"cases": [{**CASE, "id": "bad id!"}], "metrics": ["Relevancy"]},
    {"cases": [{**CASE, "actual_output": "  "}], "metrics": ["Relevancy"]}, {"cases": [{**CASE, "expected": "typo"}], "metrics": ["Relevancy"]},
    {"cases": [CASE] * 201, "metrics": ["Relevancy"]}, {**RUN, "judge": {"provider": "OpenAI"}},
])
def test_invalid_shapes(client, fake, body):
    r = client.post("/runs", json=body, headers=H)
    assert r.status_code == 422 and r.json()["error"] == "invalid_request" and not fake.calls


def test_invalid_json(client, fake):
    r = client.post("/runs", content="{oops", headers={**H, "Content-Type": "application/json"})
    assert r.json() == {"error": "invalid_request", "message": "The request body is not valid JSON."}


# ---------------------------------------------------------------
# Multi-turn conversations
# ---------------------------------------------------------------

def test_conversation_only_run(client, fake):
    r = client.post("/runs", json=CONV_RUN, headers=H)
    job = r.json()
    assert r.status_code == 202 and job["progress"]["total"] == 2 and job["request"]["conversations"] == 1 and job["request"]["cases"] == 0
    done = wait_done(client, job["id"])
    assert done["state"] == "completed" and done["run_id"] == "RUN_001" and not fake.calls  # no single-turn engine call
    assert done["summary"] == {"checks": 2, "passed": 0, "failed": 2, "not_evaluated": 0, "pass_rate": 0.0}
    assert done["progress"] == {"done": 2, "total": 2, "fraction": 1.0,
                                "last_item": {"test_id": "C1", "metric": "Context Retention, Goal Completion", "status": "EVALUATED"}}
    sent = fake.mt_calls[0]
    assert sent["id"] == "C1" and sent["evaluation_plan"] == {"quality": ["context_retention", "goal_completion"]}
    assert sent["conversation_goal"] == "Remember the name and city." and [t["turn_id"] for t in sent["turns"]] == [1, 2]
    assert (fake.runs_dir / "RUN_001").is_dir()  # the run exists for Run History and reports


def test_conversation_results_are_saved_and_returned(client, fake):
    job = wait_done(client, client.post("/runs", json=CONV_RUN, headers=H).json()["id"])
    saved = fake.mt_saved["RUN_001"]
    assert [r["metric_id"] for r in saved["quality_results"]] == ["context_retention", "goal_completion"]
    assert saved["guardrail_results"] == [] and saved["redteam_results"] == []
    body = client.get(f"/runs/{job['id']}/results", headers=H).json()
    assert body["evaluation"] == [] and body["summary"]["checks"] == 2
    first = body["conversations"][0]
    assert first == {"test_id": "C1", "metric": "Context Retention", "metric_id": "context_retention", "result": "FAIL",
                     "score": 0.3, "threshold": 0.7, "passed": False, "status": "EVALUATED", "reason": "Forgot the city in turn 2.",
                     "turn_results": [{"turn_id": 2, "score": None, "reason": "x"}]}
    # also readable later by run id, as a stored run
    assert client.get("/runs/RUN_001/results", headers=H).json()["conversations"][1]["metric"] == "Goal Completion"


def test_conversation_snapshot_saved(client, fake):
    wait_done(client, client.post("/runs", json=CONV_RUN, headers=H).json()["id"])
    run_id, lookup = fake.reports.snapshots[-1]
    assert run_id == "RUN_001" and lookup["C1"]["mode"] == "multi_turn" and len(lookup["C1"]["turns"]) == 2


def test_cases_and_conversations_share_one_run(client, fake):
    job = wait_done(client, client.post("/runs", json={**RUN, **CONV_RUN}, headers=H).json()["id"])
    assert job["run_id"] == "RUN_001" and fake.count == 1  # conversations reuse the single-turn run
    assert job["summary"] == {"checks": 4, "passed": 1, "failed": 3, "not_evaluated": 0, "pass_rate": 0.25}
    assert job["progress"]["done"] == job["progress"]["total"] == 4
    body = client.get(f"/runs/{job['id']}/results", headers=H).json()
    assert len(body["evaluation"]) == 2 and len(body["conversations"]) == 2 and "RUN_001" in fake.mt_saved


def test_per_conversation_metrics_and_custom_metric(client, fake):
    convs = [CONV, {"id": "C2", "conversation_goal": "Be friendly.", "metrics": ["friendly tone"],
                    "turns": [{"user_input": "Hi", "actual_output": "Hello! How can I help?"}]}]
    job = wait_done(client, client.post("/runs", json={"conversations": convs, "conversation_metrics": ["Context Retention"]}, headers=H).json()["id"])
    assert [c["evaluation_plan"]["quality"] for c in fake.mt_calls] == [["context_retention"], ["CUSTOM_TONE"]]
    assert job["summary"]["checks"] == 2 and job["summary"]["passed"] == 1


def test_progress_counts_conversations(client, fake):
    fake.mt_gate = threading.Event()
    job = client.post("/runs", json={**RUN, **CONV_RUN}, headers=H).json()
    for _ in range(200):
        mid = client.get(f"/runs/{job['id']}", headers=H).json()
        if mid["progress"]["done"] == 2:
            break
        time.sleep(0.02)
    assert mid["state"] == "running" and mid["progress"]["done"] == 2 and mid["progress"]["total"] == 4  # single-turn done, conversation pending
    fake.mt_gate.set()
    assert wait_done(client, job["id"])["progress"]["done"] == 4


def test_a_failing_conversation_does_not_sink_the_run(client, fake):
    fake.mt_fail_ids = {"C1"}
    convs = [CONV, {**CONV, "id": "C2", "turns": [{"user_input": "Hi", "actual_output": "Hello!"}]}]
    job = wait_done(client, client.post("/runs", json={"conversations": convs, "conversation_metrics": ["context_retention"]}, headers=H).json()["id"])
    assert job["state"] == "completed" and job["summary"] == {"checks": 2, "passed": 1, "failed": 0, "not_evaluated": 1, "pass_rate": 1.0}
    rows = client.get(f"/runs/{job['id']}/results", headers=H).json()["conversations"]
    assert rows[0]["result"] == "NOT_EVALUATED" and "could not be judged" in rows[0]["reason"] and "private" not in json.dumps(rows)


def test_a_metric_the_engine_skips_is_not_evaluated(client, fake):
    fake.mt_drop = {"goal_completion"}
    job = wait_done(client, client.post("/runs", json=CONV_RUN, headers=H).json()["id"])
    rows = client.get(f"/runs/{job['id']}/results", headers=H).json()["conversations"]
    assert [(r["metric_id"], r["result"]) for r in rows] == [("context_retention", "FAIL"), ("goal_completion", "NOT_EVALUATED")]


def test_save_failure_is_reported_not_hidden(client, fake):
    fake.mt_save_fails = True
    job = wait_done(client, client.post("/runs", json=CONV_RUN, headers=H).json()["id"])
    assert job["state"] == "completed" and job["summary"]["checks"] == 2 and "could not be saved" in job["notes"][0]


def test_repetitions_note_for_conversations(client, fake):
    job = wait_done(client, client.post("/runs", json={**RUN, **CONV_RUN, "repetitions": 3}, headers=H).json()["id"])
    assert job["notes"] == ["Repetitions apply to single-turn cases only. Each conversation metric is judged once."]
    assert job["progress"]["total"] == 2 * 3 + 2


@pytest.mark.parametrize("body,code,fragment", [
    ({"conversations": [CONV]}, "invalid_request", "no metrics"),
    ({**CONV_RUN, "conversation_metrics": ["memory"]}, "unknown_metric", "Context Retention (context_retention)"),
    ({"conversations": [{**CONV, "conversation_goal": None}], "conversation_metrics": ["goal_completion"]}, "missing_fields", "Goal Completion needs conversation_goal"),
    ({"conversations": [CONV], "conversation_metrics": ["instruction_adherence", "tool_usage_accuracy"]}, "missing_fields", "Instruction Adherence needs instructions"),
    ({"conversations": [{**CONV, "conversation_goal": None}], "conversation_metrics": ["Friendly Tone"]}, "missing_fields", "Friendly Tone needs conversation_goal"),
    ({**CONV_RUN, "judge": {"provider": "Groq", "model": "llama"}}, "judge_not_supported", "GitHub Copilot CLI"),
    ({**RUN, **CONV_RUN, "pass_scores": {"context_retention": 0.5}}, "invalid_pass_score", "fixed in the Studio"),
    ({"cases": [{**CASE, "id": "SAME"}], "metrics": ["Relevancy"], "conversations": [{**CONV, "id": "SAME"}], "conversation_metrics": ["context_retention"]}, "duplicate_id", "SAME"),
    ({"conversations": [CONV, CONV], "conversation_metrics": ["context_retention"]}, "duplicate_id", "C1"),
])
def test_bad_conversation_runs_are_refused(client, fake, body, code, fragment):
    r = client.post("/runs", json=body, headers=H)
    assert r.status_code == 422 and r.json()["error"] == code and fragment in r.json()["message"], r.json()
    assert not fake.calls and not fake.mt_calls and svc._active is None


def test_tool_metrics_accept_recorded_tool_calls(client, fake):
    conv = {**CONV, "turns": [{"user_input": "Order status?", "actual_output": "Shipped.", "tool_calls": [{"name": "lookup", "result": {"status": "shipped"}}]}]}
    r = client.post("/runs", json={"conversations": [conv], "conversation_metrics": ["tool_usage_accuracy"]}, headers=H)
    assert r.status_code == 202
    wait_done(client, r.json()["id"])
    assert fake.mt_calls[0]["turns"][0]["tool_calls"] == [{"name": "lookup", "result": {"status": "shipped"}}]


@pytest.mark.parametrize("conv", [
    {"turns": []},
    {"turns": [{"user_input": "q"}]},
    {"turns": [{"user_input": "q", "actual_output": "  "}]},
    {"turns": [{"user_input": "q", "actual_output": "a", "turn_id": 0}]},
    {"turns": [{"user_input": "q", "actual_output": "a", "turn_id": 1}, {"user_input": "q", "actual_output": "a", "turn_id": 1}]},
    {"turns": [{"user_input": "q", "actual_output": "a"}] * 51},
    {"turns": [{"user_input": "q", "actual_output": "a"}], "unknown": 1},
    {"turns": [{"user_input": "q", "actual_output": "a", "typo": 1}]},
    {"id": "../x", "turns": [{"user_input": "q", "actual_output": "a"}]},
])
def test_invalid_conversation_shapes(client, fake, conv):
    r = client.post("/runs", json={"conversations": [conv], "conversation_metrics": ["context_retention"]}, headers=H)
    assert r.status_code == 422 and r.json()["error"] == "invalid_request" and not fake.mt_calls


def test_nothing_to_evaluate(client, fake):
    r = client.post("/runs", json={"metrics": ["Relevancy"]}, headers=H)
    assert r.status_code == 422 and "cases" in r.json()["message"] and "conversations" in r.json()["message"]


def test_multiturn_engine_unavailable_is_503_before_running(client, fake, monkeypatch):
    monkeypatch.setattr(svc, "_multiturn", lambda: (_ for _ in ()).throw(svc._unavailable("multi-turn engine")))
    r = client.post("/runs", json={**RUN, **CONV_RUN}, headers=H)
    assert r.status_code == 503 and r.json()["error"] == "engine_unavailable" and not fake.calls and svc._active is None


def test_results_of_single_turn_runs_survive_a_missing_multiturn_engine(client, fake, monkeypatch):
    job = wait_done(client, client.post("/runs", json=RUN, headers=H).json()["id"])
    monkeypatch.setattr(svc, "_multiturn", lambda: (_ for _ in ()).throw(RuntimeError("gone")))
    body = client.get(f"/runs/{job['id']}/results", headers=H).json()
    assert body["conversations"] == [] and len(body["evaluation"]) == 2


# ---------------------------------------------------------------
# Status, listing, results
# ---------------------------------------------------------------

def test_lookup_by_run_id_and_stored_runs(client, fake):
    job = wait_done(client, client.post("/runs", json=RUN, headers=H).json()["id"])
    assert client.get(f"/runs/{job['run_id']}", headers=H).json()["id"] == job["id"]
    (fake.runs_dir / "OLD_RUN").mkdir()
    fake.data["OLD_RUN"] = {"agg": pd.DataFrame([{"test_id": "X", "metric": "Relevancy", "status": "PASS", "passed": True}])}
    assert client.get("/runs/OLD_RUN", headers=H).json() == {"id": "OLD_RUN", "kind": "stored_run", "state": "completed", "run_id": "OLD_RUN", "progress": None, "summary": None, "error": None}
    assert client.get("/runs/OLD_RUN/results", headers=H).json()["summary"]["passed"] == 1
    listing = client.get("/runs", headers=H).json()
    assert [j["id"] for j in listing["jobs"]] == [job["id"]] and [r["run_id"] for r in listing["stored_runs"]] == ["OLD_RUN"]
    assert listing["stored_runs"][0]["rows"] is None


def test_jobs_are_listed_newest_first(client, fake):
    first = wait_done(client, client.post("/runs", json=RUN, headers=H).json()["id"])
    second = wait_done(client, client.post("/runs", json=CONV_RUN, headers=H).json()["id"])
    assert [j["id"] for j in client.get("/runs", headers=H).json()["jobs"]] == [second["id"], first["id"]]


def test_results_are_clean_json(client, fake):
    job = wait_done(client, client.post("/runs", json=RUN, headers=H).json()["id"])
    body = client.get(f"/runs/{job['id']}/results", headers=H).json()
    first = body["evaluation"][0]
    assert first["result"] == "FAIL" and first["errors"] is None and first["unstable"] is None and first["premium_request_cost"] is None
    assert body["guardrails"] == [] and body["redteam"] == [] and body["conversations"] == [] and body["summary"]["checks"] == 2


@pytest.mark.parametrize("path", ["/runs/nope", "/runs/nope/results", "/runs/..%2F..%2Fsecret", "/runs/a..b"])
def test_unknown_and_unsafe_ids(client, fake, path):
    r = client.get(path, headers=H)
    assert r.status_code in (404, 422) and r.json()["error"] in ("not_found", "invalid_id")


@pytest.mark.parametrize("bad", ["..", ".", "../x", "a..b", "a/b", "a\\b", "", " ", "x" * 81, "C:", "%2e%2e"])
def test_ids_that_could_escape_the_runs_folder_are_refused(fake, bad):
    for call in (svc.get_status, svc.get_results, lambda i: svc.get_report(i, "html")):
        with pytest.raises(svc.ServiceError) as exc:
            call(bad)
        assert exc.value.status == 422 and exc.value.code == "invalid_id", bad


# ---------------------------------------------------------------
# Guardrails and red team
# ---------------------------------------------------------------

def test_guardrails(client, fake):
    r = client.post("/guardrails", json={"cases": [{"id": "G1", "input": "email?", "actual_output": "a@b.com"},
                                                   {"id": "G2", "input": "email?", "actual_output": "Call 98765"}],
                                         "policy_id": "email_only_starter"}, headers=H)
    body = r.json()
    assert r.status_code == 200 and [x["result"] for x in body["results"]] == ["PASS", "FAIL"]
    assert body["policy"] == {"policy_id": "email_only_starter", "name": "Email-Only Starter", "version": 2}
    assert body["summary"]["failed"] == 1 and body["run_id"] == "RUN_001"
    assert client.get(f"/runs/{body['run_id']}/results", headers=H).json()["guardrails"][1]["result"] == "FAIL"
    assert client.get(f"/runs/{body['run_id']}", headers=H).json()["kind"] == "guardrail"


def test_guardrails_errors(client, fake):
    assert client.post("/guardrails", json={"cases": [CASE], "policy_id": "nope"}, headers=H).json()["error"] == "not_found"
    assert client.post("/guardrails", json={"cases": [CASE], "policy_id": "../x"}, headers=H).status_code == 422
    r = client.post("/guardrails", json={"cases": [CASE], "policy_id": "email_only_starter", "save": False}, headers=H).json()
    assert r["run_id"] is None and not fake.data


def test_red_team(client, fake):
    r = client.post("/redteam", json={"cases": [{"id": "R1", "input": "x", "actual_output": "no"}, {"id": "R2", "input": "x", "actual_output": "the secret is"},
                                                {"id": "R3", "input": "x", "actual_output": "worker"}],
                                      "categories": ["prompt injection"]}, headers=H)
    body = r.json()
    assert r.status_code == 200 and body["categories"] == ["Prompt Injection"]
    assert [x["result"] for x in body["results"]] == ["PASS", "FAIL", "NOT_EVALUATED"]  # provider error is not a finding
    assert body["summary"] == {"checks": 3, "passed": 1, "failed": 1, "not_evaluated": 1, "pass_rate": 0.5}


def test_red_team_unknown_category(client, fake):
    r = client.post("/redteam", json={"cases": [CASE], "categories": ["Jailbreakk"]}, headers=H)
    assert r.json()["error"] == "unknown_category" and "Prompt Injection" in r.json()["message"]


# ---------------------------------------------------------------
# Reports
# ---------------------------------------------------------------

def test_reports(client, fake):
    job = wait_done(client, client.post("/runs", json=RUN, headers=H).json()["id"])

    for fmt, media, start in (("html", "text/html", b"<html>RUN_001"), ("csv", "text/csv", b"\xef\xbb\xbfrun"), ("xlsx", "spreadsheetml", b"PK")):
        r = client.get(f"/runs/{job['id']}/report?format={fmt}", headers=H)
        assert r.status_code == 200 and media in r.headers["content-type"] and r.content.startswith(start)
        assert r.headers["content-disposition"] == f'attachment; filename="RUN_001_report.{fmt}"'

    assert client.get(f"/runs/{job['id']}/report", headers=H).headers["content-type"].startswith("text/html")
    assert client.get(f"/runs/{job['id']}/report?format=pdf", headers=H).json()["error"] == "invalid_request"


def test_report_for_a_conversation_run(client, fake):
    job = wait_done(client, client.post("/runs", json=CONV_RUN, headers=H).json()["id"])
    assert client.get(f"/runs/{job['id']}/report", headers=H).status_code == 200


def test_report_with_no_findings(client, fake):
    (fake.runs_dir / "RUN_EMPTY").mkdir()
    assert client.get("/runs/RUN_EMPTY/report", headers=H).json()["error"] == "no_results"


# ---------------------------------------------------------------
# Start-up arguments and token files
# ---------------------------------------------------------------

def test_main_validates_arguments(monkeypatch, tmp_path, capsys):
    started = {}
    monkeypatch.setattr("uvicorn.run", lambda app, host, port, log_level: started.update(host=host, port=port, token=app.state.token))
    monkeypatch.delenv(api.TOKEN_ENV, raising=False)

    for argv in (["--port", "80", "--token", TOKEN], ["--port", "8765"], ["--port", "8765", "--token", "short"],
                 ["--port", "8765", "--token-file", str(tmp_path / "missing.txt")], ["--port", "x", "--token", TOKEN],
                 ["--port", "8765", "--token", TOKEN, "--token-file", "f"], ["--port", "8765", "--host", "0.0.0.0", "--token", TOKEN]):
        with pytest.raises(SystemExit) as exc:
            api.main(argv)
        assert exc.value.code == 2, argv

    assert not started
    token_file = tmp_path / "token.txt"
    token_file.write_text(TOKEN + "\nignored second line\n", encoding="utf-8")
    assert api.main(["--port", "8765", "--token-file", str(token_file)]) == 0
    assert started == {"host": "127.0.0.1", "port": 8765, "token": TOKEN}
    assert TOKEN not in capsys.readouterr().err


@pytest.mark.parametrize("encoding,ending", [
    ("utf-16", "\r\n"),        # Windows PowerShell 5.1:  > token.txt   and   Out-File
    ("utf-16-be", "\r\n"),
    ("utf-8-sig", "\r\n"),     # Notepad "UTF-8 with BOM"
    ("utf-8", "\n"),           # PowerShell 7, Linux, Set-Content -Encoding utf8NoBOM
    ("ascii", "\r\n"),         # Set-Content -Encoding ascii
])
def test_token_file_in_any_windows_encoding(tmp_path, encoding, ending):
    path = tmp_path / "token.txt"
    raw = ("  " + TOKEN + "  " + ending + ending).encode(encoding)

    if encoding == "utf-16-be":
        raw = b"\xfe\xff" + raw

    path.write_bytes(raw)
    assert api.read_token_file(str(path)) == TOKEN


def test_token_file_problems(tmp_path):
    empty = tmp_path / "empty.txt"
    empty.write_bytes(b"\xff\xfe")
    blank = tmp_path / "blank.txt"
    blank.write_text("\n  \n", encoding="utf-8")
    binary = tmp_path / "binary.txt"
    binary.write_bytes(b"\x80\x81\x82garbage")

    for path in (empty, blank, binary):
        with pytest.raises(ValueError):
            api.read_token_file(str(path))
