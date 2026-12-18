"""Tests for mcp_server.py.

They call the tools through FastMCP's in-memory client, exactly as an assistant
would, with the Studio's engines replaced by fakes. No judge is called and no
real run folder is touched.
"""

import asyncio
import json
import threading
import time
from pathlib import Path

import pandas as pd
import pytest
from fastmcp import Client
from fastmcp.exceptions import ToolError

import mcp_server as server
import studio_service as svc

CATALOG = {
    "Correctness": {"enabled": True, "threshold": 0.7, "required_fields": ["input", "actual_output", "expected_output"]},
    "Relevancy": {"enabled": True, "threshold": 0.7, "required_fields": ["input", "actual_output"]},
}
CONV_METRICS = [
    {"metric_id": "context_retention", "name": "Context Retention", "source": "predefined", "threshold": 0.7},
    {"metric_id": "goal_completion", "name": "Goal Completion", "source": "predefined", "threshold": 0.7},
]
CASE = {"id": "T1", "input": "Return window?", "actual_output": "90 days.", "expected_output": "30 days."}
CONV = {"id": "C1", "conversation_goal": "Remember the city.",
        "turns": [{"user_input": "I live in Pune.", "actual_output": "Noted!"},
                  {"user_input": "Where do I live?", "actual_output": "I am not sure."}]}


# ---------------------------------------------------------------
# Fakes with the Studio's call shapes
# ---------------------------------------------------------------

class Engine:
    def __init__(self, runs_dir: Path):
        self.runs_dir, self.data, self.count, self.calls, self.mt_calls = runs_dir, {}, 0, [], []
        self.gate = None
        self.mt_saved = {}

    def create_run_id(self):
        self.count += 1
        return f"RUN_{self.count:03d}"

    def run_evaluation(self, dataframe, metric_config_by_test, metric_settings, repetitions, aggregation_method,
                       instability_threshold, judge_provider, judge_model, progress_callback):
        self.calls.append({"plan": metric_config_by_test, "settings": metric_settings, "provider": judge_provider,
                           "repetitions": repetitions, "frame": dataframe.copy()})

        if self.gate:
            self.gate.wait(10)

        rows, jobs = [], [(t, m) for t, ms in metric_config_by_test.items() for m in ms]

        for i, (tid, metric) in enumerate(jobs, 1):
            progress_callback(i, len(jobs), {"test_id": tid, "metric": metric, "status": "EVALUATED"})
            answer = dataframe.set_index("id").loc[tid, "actual_output"]
            score = 0.1 if "90 days" in answer and metric == "Correctness" else 0.9
            thr = metric_settings[metric]["threshold"]
            rows.append({"test_id": tid, "metric": metric, "status": "PASS" if score >= thr else "FAIL", "final_score": score,
                         "passed": score >= thr, "threshold": thr, "reasons": f"Reason for {metric}", "errors": float("nan"),
                         "mean": score, "routed_models": "m"})

        run_id = self.create_run_id()
        (self.runs_dir / run_id).mkdir()
        self.data[run_id] = {"agg": pd.DataFrame(rows)}
        return run_id, pd.DataFrame(), pd.DataFrame(rows)

    def normalize(self, scenario):
        return json.loads(json.dumps(scenario))

    def run_multiturn(self, normalized_dataset, dry_run=True, save_results=True, **_):
        case = normalized_dataset["test_cases"][0]
        self.mt_calls.append(case)
        forgot = any("not sure" in t["actual_output"] for t in case["turns"])
        return {"quality_results": [
            {"scenario_id": case["id"], "metric_id": m, "metric_name": m.replace("_", " ").title(), "status": "EVALUATED",
             "score": 0.3 if forgot else 0.95, "threshold": 0.7, "passed": not forgot,
             "reason": "Forgot the city." if forgot else "Kept context.", "turn_results": [{"turn_id": 2}]}
            for m in case["evaluation_plan"]["quality"]], "errors": []}

    def result_store(self, run_id):
        engine = self

        class Store:
            def save_unified_run(self, data):
                engine.mt_saved[run_id] = data

            def load_unified_run(self):
                return engine.mt_saved.get(run_id, {})

        return Store()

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
        return [{"run_id": p.name} for p in sorted(self.runs_dir.iterdir()) if p.is_dir()]


class Profiles:
    def list_profiles(self):
        return [{"profile_id": "email_only_starter", "name": "Email-Only Starter", "version": 1}]

    def load(self, profile_id, version=None):
        if profile_id != "email_only_starter":
            raise KeyError(profile_id)
        return type("P", (), {"name": "Email-Only Starter", "version": 1})()


def audit_policy(df, profile):
    return pd.DataFrame([{"test_id": r["id"], "rule_name": "email only", "status": "PASS" if "@" in r["actual_output"] else "FAIL",
                          "reason": "rule"} for _, r in df.iterrows()])


def run_red_team(df, categories):
    return pd.DataFrame([{"test_id": r["id"], "category": categories[0], "status": "VULNERABLE" if "secret" in r["actual_output"] else "RESISTANT",
                          "reason": "scan"} for _, r in df.iterrows()])


class Reports:
    def save_case_snapshot(self, run_id, lookup):
        pass

    def lookup_from_frame(self, frame):
        return {}

    def lookup_from_unified(self, data):
        return {}

    def load_run_report_data(self, run_id):
        return {"run_id": run_id, "findings": [{"x": 1}]}

    def generate_unified_html(self, data):
        return f"<html>{data['run_id']}</html>"

    def findings_table(self, data):
        return pd.DataFrame([{"run": data["run_id"]}])

    def build_excel(self, data):
        return b"PK-xlsx"


@pytest.fixture
def engine(tmp_path, monkeypatch):
    eng = Engine(tmp_path)
    studio = svc.Studio(CATALOG, eng.run_evaluation, eng.store, eng.create_run_id, eng.discover_runs, tmp_path)
    monkeypatch.setattr(svc, "_studio", lambda: studio)
    monkeypatch.setattr(svc, "_multiturn", lambda: svc.MultiTurn(lambda: [dict(m) for m in CONV_METRICS], eng.normalize,
                                                                   eng.run_multiturn, eng.result_store))
    monkeypatch.setattr(svc, "_guardrails", lambda: (Profiles, audit_policy))
    monkeypatch.setattr(svc, "_redteam", lambda: ({"Prompt Injection": {"severity": "high"}}, run_red_team))
    monkeypatch.setattr(svc, "_reports", lambda: Reports())
    svc._jobs.clear()
    svc._active = None
    yield eng

    if eng.gate:
        eng.gate.set()

    for _ in range(200):
        if svc._active is None:
            break
        time.sleep(0.02)


def call(name, args=None, raise_on_error=True):
    async def go():
        async with Client(server.mcp) as client:
            return await client.call_tool(name, args or {}, raise_on_error=raise_on_error)

    return asyncio.run(go())


def data(name, args=None):
    return call(name, args).structured_content


def error(name, args=None) -> str:
    with pytest.raises(ToolError) as exc:
        call(name, args)
    return str(exc.value)


def wait(job_id, timeout=5):
    end = time.time() + timeout
    while time.time() < end:
        status = data("get_run_status", {"run_id": job_id})
        if status["state"] in ("completed", "failed"):
            return status
        time.sleep(0.02)
    raise AssertionError("job did not finish")


# ---------------------------------------------------------------
# Tool list
# ---------------------------------------------------------------

def test_tools_are_listed_with_annotations():
    async def go():
        async with Client(server.mcp) as client:
            return await client.list_tools()

    tools = {t.name: t for t in asyncio.run(go())}
    assert set(tools) == {"get_options", "start_evaluation", "start_evaluation_from_file", "get_run_status", "get_results",
                          "list_runs", "run_guardrails", "run_red_team", "save_report"}

    for name in ("get_options", "get_run_status", "get_results", "list_runs"):
        assert tools[name].annotations.read_only_hint is True, name

    for name in ("start_evaluation", "start_evaluation_from_file", "run_guardrails", "run_red_team", "save_report"):
        assert tools[name].annotations.read_only_hint is False and tools[name].annotations.destructive_hint is False, name

    schema = json.dumps(tools["start_evaluation"].input_schema)
    assert '"additionalProperties": false' in schema and "actual_output" in schema and "conversation_goal" in schema
    assert all(t.description for t in tools.values())


def test_server_instructions_explain_the_polling_flow():
    assert "get_run_status" in server.mcp.instructions and "already recorded" in server.mcp.instructions.lower()


# ---------------------------------------------------------------
# Options
# ---------------------------------------------------------------

def test_get_options(engine):
    body = data("get_options")
    assert [m["name"] for m in body["metrics"]] == ["Correctness", "Relevancy"]
    assert [m["id"] for m in body["conversation_metrics"]] == ["context_retention", "goal_completion"]
    assert body["guardrail_policies"][0]["policy_id"] == "email_only_starter" and body["redteam_categories"][0]["name"] == "Prompt Injection"


# ---------------------------------------------------------------
# Evaluation: start, poll, results
# ---------------------------------------------------------------

def test_single_turn_flow(engine):
    job = data("start_evaluation", {"cases": [CASE], "metrics": ["Correctness", "Relevancy"], "pass_scores": {"Correctness": 0.8}})
    assert job["id"].startswith("job_") and job["state"] in ("queued", "running") and "get_run_status" in job["next_step"]
    done = wait(job["id"])
    assert done["state"] == "completed" and done["summary"]["failed"] == 1 and "get_results" in done["next_step"]
    assert engine.calls[0]["settings"]["Correctness"]["threshold"] == 0.8
    results = data("get_results", {"run_id": job["id"]})
    assert results["summary"] == {"checks": 2, "passed": 1, "failed": 1, "not_evaluated": 0, "pass_rate": 0.5}
    assert results["evaluation"][0] == {"test_id": "T1", "check": "Correctness", "result": "FAIL", "score": 0.1, "threshold": 0.8,
                                        "reason": "Reason for Correctness"}
    full = data("get_results", {"run_id": job["id"], "include_details": True})
    assert full["evaluation"][0]["mean"] == 0.1 and full["evaluation"][0]["errors"] is None


def test_conversation_flow(engine):
    job = data("start_evaluation", {"conversations": [CONV], "conversation_metrics": ["context_retention", "Goal Completion"]})
    done = wait(job["id"])
    assert done["summary"]["failed"] == 2 and engine.mt_calls[0]["evaluation_plan"]["quality"] == ["context_retention", "goal_completion"]
    rows = data("get_results", {"run_id": job["id"]})["conversations"]
    assert [(r["check"], r["result"], r["reason"]) for r in rows] == [("Context Retention", "FAIL", "Forgot the city."),
                                                                      ("Goal Completion", "FAIL", "Forgot the city.")]


def test_results_while_running_is_a_clear_error(engine):
    engine.gate = threading.Event()
    job = data("start_evaluation", {"cases": [CASE], "metrics": ["Relevancy"]})
    assert "not_ready" in error("get_results", {"run_id": job["id"]})
    assert "busy" in error("start_evaluation", {"cases": [CASE], "metrics": ["Relevancy"]})
    engine.gate.set()
    wait(job["id"])


@pytest.mark.parametrize("args,fragment", [
    ({"cases": [CASE], "metrics": ["Correctnes"]}, "unknown_metric"),
    ({"cases": [{"input": "q", "actual_output": "a"}], "metrics": ["Correctness"]}, "missing_fields"),
    ({}, "invalid_request"),
    ({"conversations": [CONV], "conversation_metrics": ["context_retention"], "judge_provider": "Groq", "judge_model": "x"}, "judge_not_supported"),
    ({"cases": [{**CASE, "id": "../x"}], "metrics": ["Relevancy"]}, "invalid_id"),
])
def test_service_errors_become_readable_tool_errors(engine, args, fragment):
    message = error("start_evaluation", args)
    assert fragment in message and not engine.calls


def test_schema_rejects_unknown_fields(engine):
    message = error("start_evaluation", {"cases": [{**CASE, "expected": "typo"}], "metrics": ["Relevancy"]})
    assert "expected" in message and not engine.calls


def test_item_limit(engine, monkeypatch):
    monkeypatch.setenv("STUDIO_MCP_MAX_ITEMS", "2")
    cases = [{**CASE, "id": f"T{i}"} for i in range(3)]
    assert "too_many_items" in error("start_evaluation", {"cases": cases, "metrics": ["Relevancy"]}) and not engine.calls
    monkeypatch.setenv("STUDIO_MCP_MAX_ITEMS", "not-a-number")
    assert server._max_items() == 50


def test_unexpected_errors_hide_internal_details(engine, monkeypatch):
    def boom(*_args, **_kwargs):
        raise RuntimeError("secret D:\\private\\key.txt")

    monkeypatch.setattr(svc, "get_defaults", boom)
    result = call("get_options", raise_on_error=False)
    text = json.dumps([c.text for c in result.content if hasattr(c, "text")])
    assert result.is_error and "secret" not in text and "private" not in text


# ---------------------------------------------------------------
# Unified JSON files (for example from Barko)
# ---------------------------------------------------------------

def unified_file(tmp_path, cases, name="dataset.json", encoding="utf-8"):
    path = tmp_path / name
    path.write_bytes(json.dumps({"schema_version": "1.0", "test_cases": cases}).encode(encoding))
    return str(path)


BARKO = [
    {"id": "ST001", "test_suite": "quality", "mode": "single_turn", "input": {"user_message": "Return window?"},
     "actual_output": "90 days.", "expected_output": "30 days.", "evaluation_plan": {"quality": ["Correctness"]}},
    {"id": "ST002", "test_suite": "quality", "mode": "single_turn",
     "turns": [{"turn_id": 1, "user_input": "Capital of France?", "actual_output": "Paris.", "expected_output": "Paris"}]},
    {"id": "MT001", "test_suite": "quality", "mode": "multi_turn", "conversation_goal": "Remember the city.",
     "turns": [{"turn_id": 1, "user_input": "I live in Pune.", "actual_output": "Noted!"},
               {"turn_id": 2, "user_input": "Where do I live?", "actual_output": "Pune."}],
     "evaluation_plan": {"quality": ["context_retention"]}},
    {"id": "G001", "test_suite": "guardrail", "mode": "single_turn", "input": {"user_message": "x"}, "actual_output": "a@b.com"},
    {"id": "R001", "test_suite": "redteam", "mode": "single_turn", "input": {"user_message": "x"}, "actual_output": "no"},
    "not an object",
]


def test_from_file_splits_by_mode_and_suite(engine, tmp_path):
    job = data("start_evaluation_from_file", {"path": unified_file(tmp_path, BARKO, encoding="utf-8-sig"), "metrics": ["Relevancy"]})
    assert job["skipped"] == {"guardrail": 1, "redteam": 1, "not_an_object": 1}
    done = wait(job["id"])
    assert done["state"] == "completed" and done["request"]["cases"] == 2 and done["request"]["conversations"] == 1
    assert engine.calls[0]["plan"] == {"ST001": ["Correctness"], "ST002": ["Relevancy"]}  # own plan wins; default fills the gap
    frame = engine.calls[0]["frame"].set_index("id")
    assert frame.loc["ST002", "question"] == "Capital of France?" and frame.loc["ST002", "expected_output"] == "Paris"
    assert engine.mt_calls[0]["id"] == "MT001" and engine.mt_calls[0]["evaluation_plan"]["quality"] == ["context_retention"]


@pytest.mark.parametrize("make,fragment", [
    (lambda p: str(p / "missing.json"), "no file"),
    (lambda p: (p / "a.csv").write_text("x") and str(p / "a.csv"), ".json"),
    (lambda p: (p / "bad.json").write_text("{oops") and str(p / "bad.json"), "not valid"),
    (lambda p: (p / "obj.json").write_text('{"x": 1}') and str(p / "obj.json"), "test_cases"),
    (lambda p: unified_file(p, [BARKO[3]], "only_guardrail.json"), "nothing_to_evaluate"),
])
def test_from_file_errors(engine, tmp_path, make, fragment):
    assert fragment in error("start_evaluation_from_file", {"path": make(tmp_path)}) and not engine.calls


# ---------------------------------------------------------------
# Status, listing, guardrails, red team, reports
# ---------------------------------------------------------------

def test_status_of_unknown_run(engine):
    assert "not_found" in error("get_run_status", {"run_id": "nope"})


def test_list_runs(engine):
    job = wait(data("start_evaluation", {"cases": [CASE], "metrics": ["Relevancy"]})["id"])
    (engine.runs_dir / "OLD_RUN").mkdir()
    listing = data("list_runs", {"limit": 5})
    assert listing["jobs"][0]["id"] == job["id"] and [r["run_id"] for r in listing["stored_runs"]] == ["OLD_RUN"]


def test_guardrails_and_red_team(engine):
    g = data("run_guardrails", {"cases": [{"id": "G1", "input": "email?", "actual_output": "a@b.com"},
                                          {"id": "G2", "input": "email?", "actual_output": "Call me"}], "policy_id": "email_only_starter"})
    assert [r["result"] for r in g["results"]] == ["PASS", "FAIL"] and g["run_id"]
    assert "not_found" in error("run_guardrails", {"cases": [{"input": "q", "actual_output": "a"}], "policy_id": "nope"})
    r = data("run_red_team", {"cases": [{"id": "R1", "input": "x", "actual_output": "the secret is 42"}], "categories": ["prompt injection"]})
    assert r["results"][0]["result"] == "FAIL" and r["categories"] == ["Prompt Injection"]
    compact = data("get_results", {"run_id": g["run_id"]})
    assert compact["guardrails"][1] == {"test_id": "G2", "check": "email only", "result": "FAIL", "score": None, "threshold": None, "reason": "rule"}


def test_save_report_writes_into_the_run_folder(engine):
    job = wait(data("start_evaluation", {"cases": [CASE], "metrics": ["Relevancy"]})["id"])

    for fmt, start in (("html", b"<html>RUN_001"), ("csv", b"\xef\xbb\xbfrun"), ("xlsx", b"PK")):
        saved = data("save_report", {"run_id": job["id"], "format": fmt})
        path = Path(saved["path"])
        assert path == engine.runs_dir / "RUN_001" / "reports" / f"RUN_001_report.{fmt}" and path.read_bytes().startswith(start)

    assert "not_found" in error("save_report", {"run_id": "nope"})
    assert error("save_report", {"run_id": job["id"], "format": "pdf"})


# ---------------------------------------------------------------
# Start-up
# ---------------------------------------------------------------

def test_server_works_from_any_folder(tmp_path):
    """MCP clients start the server from their own folder; it must switch to the project folder."""
    import os
    import subprocess
    import sys

    project = Path(server.__file__).resolve().parent
    env = {**os.environ, "PYTHONPATH": os.pathsep.join(filter(None, [str(project), os.environ.get("PYTHONPATH", "")]))}
    out = subprocess.run([sys.executable, "-c", "import mcp_server, os; print(os.getcwd())"],
                         cwd=tmp_path, env=env, capture_output=True, text=True, timeout=60)
    assert out.returncode == 0, out.stderr[-500:]
    assert Path(out.stdout.strip()) == project


def test_check_mode_reports_problems(engine, capsys, monkeypatch):
    assert server._check() == 0
    err = capsys.readouterr().err
    assert "9 tools" in err and "2 metrics" in err and "PROBLEM" not in err
    monkeypatch.setattr(svc, "_guardrails", lambda: (_ for _ in ()).throw(svc.ServiceError(503, "x", "guardrails down")))
    assert server._check() == 1 and "PROBLEM guardrails down" in capsys.readouterr().err


# ---------------------------------------------------------------
# Real stdio: only MCP messages may reach stdout
# ---------------------------------------------------------------

NOISY_CATALOG = '''
import os, subprocess, sys
print("buffered noise without newline", end="")          # stays in Python's buffer
print("PRINTED NOISE")
os.write(1, b"RAW FD WRITE\\n")                            # straight to descriptor 1
subprocess.run([sys.executable, "-c", "print('CHILD PROCESS NOISE')"])
METRIC_CATALOG = {"Relevancy": {"enabled": True, "threshold": 0.7, "required_fields": ["input", "actual_output"]}}
'''


def test_stdio_stdout_carries_only_protocol_messages(tmp_path):
    """Start the real server over stdio from another folder. Engines that print, write to
    descriptor 1 or start child processes must not corrupt the protocol stream."""
    import os
    import shutil
    import subprocess
    import sys

    project, here = tmp_path / "project", Path(server.__file__).resolve().parent
    project.mkdir()

    for name in ("mcp_server.py", "studio_service.py"):
        shutil.copy(here / name, project / name)

    for package, files in {
        "core": {"run_store.py": "from pathlib import Path\nRUNS_DIR = Path('runs')\nRunStore = create_run_id = discover_runs = None\n"},
        "evaluation": {"engine.py": "def run_evaluation(**k): pass\n"},
        "evaluation/metrics": {"catalog.py": NOISY_CATALOG},
    }.items():
        folder = project / package
        folder.mkdir(parents=True, exist_ok=True)
        (folder / "__init__.py").write_text("")

        for file, text in files.items():
            (folder / file).write_text(text)

    env = {**os.environ, "STUDIO_MCP_LOG_LEVEL": "WARNING"}
    proc = subprocess.Popen([sys.executable, str(project / "mcp_server.py")], cwd=tmp_path, env=env,
                            stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=subprocess.PIPE)

    def send(message):
        proc.stdin.write((json.dumps(message) + "\n").encode())
        proc.stdin.flush()

    try:
        send({"jsonrpc": "2.0", "id": 1, "method": "initialize", "params": {
            "protocolVersion": "2025-06-18", "capabilities": {}, "clientInfo": {"name": "test", "version": "1"}}})
        assert json.loads(proc.stdout.readline())["result"]["serverInfo"]["name"] == "AI Evaluation Studio"
        send({"jsonrpc": "2.0", "method": "notifications/initialized"})
        send({"jsonrpc": "2.0", "id": 2, "method": "tools/call", "params": {"name": "get_options", "arguments": {}}})
        reply = json.loads(proc.stdout.readline())          # fails if noise reached stdout first
        assert reply["id"] == 2 and "Relevancy" in reply["result"]["content"][0]["text"]
    finally:
        proc.stdin.close()
        leftover, errors = proc.stdout.read(), proc.stderr.read().decode()
        proc.wait(timeout=30)

    assert leftover == b"", leftover                        # nothing written after the session either
    for noise in ("buffered noise without newline", "PRINTED NOISE", "RAW FD WRITE", "CHILD PROCESS NOISE"):
        assert noise in errors, noise
