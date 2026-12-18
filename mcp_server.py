"""AI Evaluation Studio - local MCP server (FastMCP, stdio).

An AI assistant (Claude Desktop, VS Code, an MCP-capable agent) starts this
file as a subprocess and calls its tools. It uses the same studio_service.py
as the REST API, so results, run folders and reports are identical.

    python mcp_server.py               serve over stdio (what MCP clients do)
    python mcp_server.py --check       list the tools and check the Studio loads, then exit
    fastmcp dev inspector mcp_server.py   open the MCP Inspector (needs Node.js)

Nothing listens on a network port. Only the program that starts this file can
talk to it. Logs go to stderr; stdout carries only MCP messages.
"""

from __future__ import annotations

import io
import json
import logging
import os
import sys
from pathlib import Path
from typing import Annotated, Any, Dict, List, Literal, Optional

ROOT = Path(__file__).resolve().parent

# MCP clients start servers from their own folder. The Studio reads paths such as
# runs/ relative to the project, so work from the project folder and import from it.
os.chdir(ROOT)

if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

logging.basicConfig(
    stream=sys.stderr,
    level=os.environ.get("STUDIO_MCP_LOG_LEVEL", "INFO").upper(),
    format="%(asctime)s %(levelname)s %(name)s: %(message)s",
)

from fastmcp import FastMCP  # noqa: E402
from fastmcp.exceptions import ToolError  # noqa: E402
from mcp.types import ToolAnnotations  # noqa: E402
from pydantic import BaseModel, ConfigDict, Field  # noqa: E402

import studio_service as svc  # noqa: E402

log = logging.getLogger("studio.mcp")

VERSION = "1.0.0"
MAX_FILE_BYTES = 20 * 1024 * 1024


def _max_items() -> int:
    """Most test cases plus conversations one tool call may start. Limits judge spend."""
    try:
        return max(1, int(os.environ.get("STUDIO_MCP_MAX_ITEMS", "50")))
    except ValueError:
        return 50


# =====================================================================
# Input shapes (the assistant sees these as the tools' JSON schemas)
# =====================================================================

class Strict(BaseModel):
    model_config = ConfigDict(extra="forbid")


class Case(Strict):
    """One single-turn test case: a question and the chatbot's recorded answer."""

    id: Optional[str] = Field(default=None, description="Your ID (letters, digits, _ . -). Generated when omitted.")
    input: str = Field(description="What the user asked the chatbot.")
    actual_output: str = Field(description="The chatbot's recorded response. This is what gets judged.")
    expected_output: Optional[str] = Field(default=None, description="The correct answer. Needed by most metrics.")
    reference_context: Optional[str] = Field(default=None, description="Source text. Needed by Reference Groundedness.")
    metrics: Optional[List[str]] = Field(default=None, description="Metrics for this case only. Overrides 'metrics'.")


class Turn(Strict):
    turn_id: Optional[int] = Field(default=None, ge=1, description="Turn number. Defaults to the position.")
    user_input: str = Field(description="What the user said in this turn.")
    actual_output: str = Field(description="The chatbot's recorded reply in this turn.")
    tool_calls: Optional[List[Dict[str, Any]]] = Field(default=None, description="Recorded tool calls with their results.")


class Conversation(Strict):
    """One multi-turn conversation that was already recorded."""

    id: Optional[str] = Field(default=None, description="Your ID. Generated when omitted.")
    turns: List[Turn] = Field(min_length=1, description="The turns in order.")
    conversation_goal: Optional[str] = Field(default=None, description="What the user wanted. Needed by Goal Completion.")
    instructions: Optional[List[str]] = Field(default=None, description="Needed by Instruction Adherence.")
    expected_information: Optional[List[str]] = Field(default=None, description="Needed by Conversation Completeness.")
    recovery_events: Optional[List[Dict[str, Any]]] = Field(default=None, description="Needed by Error Recovery.")
    attachments: Optional[List[Dict[str, Any]]] = Field(default=None, description="Needed by Attachment Groundedness.")
    metrics: Optional[List[str]] = Field(default=None, description="Metrics for this conversation only.")


class PlainCase(Strict):
    id: Optional[str] = None
    input: str = Field(description="What the user asked.")
    actual_output: str = Field(description="The chatbot's recorded response.")


# =====================================================================
# Helpers
# =====================================================================

def _call(func, *args, **kwargs):
    """Run a service function; turn expected problems into clear tool errors."""
    try:
        return func(*args, **kwargs)
    except svc.ServiceError as error:
        raise ToolError(f"{error.code}: {error.message}")


def _dump(items) -> List[dict]:
    return [item.model_dump(exclude_none=True) for item in items or []]


def _check_size(cases: int, conversations: int) -> None:
    limit = _max_items()

    if cases + conversations > limit:
        raise ToolError(f"too_many_items: at most {limit} cases and conversations per call (got {cases + conversations}). "
                        "Split the work, or raise STUDIO_MCP_MAX_ITEMS.")


def _with_hint(job: dict) -> dict:
    state = job.get("state")

    if state in ("queued", "running"):
        job["next_step"] = (f"Call get_run_status with run_id='{job['id']}' again in about 30 seconds. "
                            "Each judged check takes roughly half a minute.")
    elif state == "completed":
        job["next_step"] = f"Call get_results with run_id='{job['id']}', or save_report for a file."
    elif state == "failed":
        job["next_step"] = "The evaluation failed. Check the server log (stderr of this MCP server)."

    return job


def _compact(results: dict) -> dict:
    """Short rows an assistant can read without flooding its context."""

    def row(r: dict, check: str, score_key: str, reason_keys) -> dict:
        reason = next((r.get(k) for k in reason_keys if r.get(k)), "")
        return {"test_id": r.get("test_id"), "check": r.get(check), "result": r.get("result"),
                "score": r.get(score_key), "threshold": r.get("threshold"), "reason": reason}

    return {
        "run_id": results.get("run_id"),
        "summary": results.get("summary"),
        "evaluation": [row(r, "metric", "final_score", ("reasons", "errors")) for r in results.get("evaluation", [])],
        "conversations": [row(r, "metric", "score", ("reason",)) for r in results.get("conversations", [])],
        "guardrails": [row(r, "rule_name" if "rule_name" in r else "check", "score", ("reason", "message")) for r in results.get("guardrails", [])],
        "redteam": [row(r, "category", "score", ("reason",)) for r in results.get("redteam", [])],
    }


def _from_unified(data: Any) -> dict:
    """Split a unified JSON dataset (for example from Barko) into cases and conversations."""
    items = data.get("test_cases") if isinstance(data, dict) else data

    if not isinstance(items, list):
        raise ToolError("invalid_file: the JSON needs a 'test_cases' list (or be a list of test cases).")

    cases, conversations, skipped = [], [], {}

    for item in items:
        if not isinstance(item, dict):
            skipped["not_an_object"] = skipped.get("not_an_object", 0) + 1
            continue

        suite = str(item.get("test_suite") or "quality").strip().lower()

        if suite != "quality":
            skipped[suite] = skipped.get(suite, 0) + 1
            continue

        plan = (item.get("evaluation_plan") or {}).get("quality") or None
        turns = item.get("turns") if isinstance(item.get("turns"), list) else []

        if item.get("mode") == "multi_turn":
            conv = {"id": item.get("id"), "turns": [
                {k: t[k] for k in ("turn_id", "user_input", "actual_output", "tool_calls") if isinstance(t, dict) and t.get(k) not in (None, "", [])}
                for t in turns]}

            for key in ("conversation_goal", "instructions", "expected_information", "recovery_events",
                        "attachments", "reference_context", "expected_tool_calls", "prohibited_tools"):
                if item.get(key) not in (None, "", [], {}):
                    conv[key] = item[key]

            if plan:
                conv["metrics"] = plan

            conversations.append(conv)
            continue

        first = turns[0] if turns and isinstance(turns[0], dict) else {}
        question = item.get("input")

        if isinstance(question, dict):
            question = question.get("user_message") or question.get("question")

        case = {"id": item.get("id"),
                "input": question or item.get("question") or first.get("user_input"),
                "actual_output": item.get("actual_output") or first.get("actual_output")}

        for key in ("expected_output", "reference_context"):
            value = item.get(key) or first.get(key)

            if value:
                case[key] = value

        if plan:
            case["metrics"] = plan

        cases.append(case)

    return {"cases": cases, "conversations": conversations, "skipped": skipped}


# =====================================================================
# The server and its tools
# =====================================================================

mcp = FastMCP(
    name="AI Evaluation Studio",
    version=VERSION,
    mask_error_details=True,  # unexpected errors reach the assistant without internal details
    instructions=(
        "Evaluates chatbot responses that were ALREADY recorded; it never talks to a chatbot. "
        "Start with get_options to learn metric names. Quality evaluations take minutes: call "
        "start_evaluation (or start_evaluation_from_file), then poll get_run_status about every "
        "30 seconds until state is completed, then call get_results. Guardrails and red-team "
        "checks are fast and return results directly. Each judged check uses one judge request, "
        "so only evaluate what the user asked for. NOT_EVALUATED means a check could not be "
        "judged; it is not a failure of the chatbot."
    ),
)

READ = ToolAnnotations(read_only_hint=True, open_world_hint=False)
WRITE = ToolAnnotations(read_only_hint=False, destructive_hint=False, idempotent_hint=False, open_world_hint=False)
REPORT = ToolAnnotations(read_only_hint=False, destructive_hint=False, idempotent_hint=True, open_world_hint=False)


@mcp.tool(annotations=READ)
def get_options() -> dict:
    """List what can be evaluated: single-turn metrics (with pass scores and required fields),
    conversation metrics, judges, saved guardrail policies and red-team categories."""
    return _call(svc.get_defaults)


@mcp.tool(annotations=WRITE)
def start_evaluation(
    cases: Annotated[Optional[List[Case]], Field(description="Single-turn test cases.")] = None,
    metrics: Annotated[Optional[List[str]], Field(description="Single-turn metrics for every case without its own, e.g. Correctness, Relevancy.")] = None,
    conversations: Annotated[Optional[List[Conversation]], Field(description="Multi-turn conversations.")] = None,
    conversation_metrics: Annotated[Optional[List[str]], Field(description="Conversation metrics, e.g. context_retention, goal_completion.")] = None,
    pass_scores: Annotated[Optional[Dict[str, float]], Field(description="Optional pass score (0 to 1) per single-turn metric.")] = None,
    judge_provider: Annotated[Literal["GitHub Copilot CLI", "Gemini", "Groq"], Field(description="Who judges. Conversations need GitHub Copilot CLI.")] = "GitHub Copilot CLI",
    judge_model: Annotated[Optional[str], Field(description="Model name for Gemini or Groq. Leave empty for GitHub Copilot CLI.")] = None,
    repetitions: Annotated[Literal[1, 3, 5], Field(description="Judge each single-turn metric this many times.")] = 1,
) -> dict:
    """Start judging recorded chatbot responses in the background. Returns a job at once.

    Send single-turn 'cases', multi-turn 'conversations', or both. Then poll get_run_status.
    Only one evaluation runs at a time."""
    _check_size(len(cases or []), len(conversations or []))
    job = _call(svc.start_run, cases=_dump(cases), metrics=metrics or [], pass_scores=pass_scores or {},
                judge_provider=judge_provider, judge_model=judge_model, repetitions=repetitions,
                conversations=_dump(conversations), conversation_metrics=conversation_metrics or [])
    return _with_hint(job)


@mcp.tool(annotations=WRITE)
def start_evaluation_from_file(
    path: Annotated[str, Field(description="Full path to a unified JSON dataset, for example one made by Barko.")],
    metrics: Annotated[Optional[List[str]], Field(description="Single-turn metrics for cases whose dataset plan names none.")] = None,
    conversation_metrics: Annotated[Optional[List[str]], Field(description="Conversation metrics for conversations whose plan names none.")] = None,
) -> dict:
    """Evaluate the quality cases of a unified JSON dataset file.

    Single-turn and multi-turn cases are told apart by their 'mode'. Each case uses its own
    evaluation_plan.quality when present. Guardrail and red-team cases are skipped and counted:
    use run_guardrails and run_red_team for those."""
    file = Path(path).expanduser()

    if file.suffix.lower() != ".json":
        raise ToolError("invalid_file: give the path of a .json dataset.")

    if not file.is_file():
        raise ToolError(f"invalid_file: no file at {file}.")

    if file.stat().st_size > MAX_FILE_BYTES:
        raise ToolError(f"invalid_file: the file is larger than {MAX_FILE_BYTES // (1024 * 1024)} MB.")

    try:
        data = json.loads(file.read_bytes().decode("utf-8-sig"))
    except (UnicodeDecodeError, ValueError) as error:
        raise ToolError(f"invalid_file: the file is not valid UTF-8 JSON ({str(error)[:120]}).")

    split = _from_unified(data)

    if not split["cases"] and not split["conversations"]:
        raise ToolError(f"nothing_to_evaluate: the file has no quality test cases. Skipped: {split['skipped'] or 'none'}.")

    _check_size(len(split["cases"]), len(split["conversations"]))
    job = _call(svc.start_run, cases=split["cases"], metrics=metrics or [],
                conversations=split["conversations"], conversation_metrics=conversation_metrics or [])
    job["skipped"] = split["skipped"]
    return _with_hint(job)


@mcp.tool(annotations=READ)
def get_run_status(
    run_id: Annotated[str, Field(description="The job id from start_evaluation (job_...), or a stored run id.")],
) -> dict:
    """Progress of an evaluation: state (queued, running, completed, failed), done/total and summary."""
    return _with_hint(_call(svc.get_status, run_id))


@mcp.tool(annotations=READ)
def get_results(
    run_id: Annotated[str, Field(description="A job id or run id.")],
    include_details: Annotated[bool, Field(description="Return every column (long). Default: short rows.")] = False,
) -> dict:
    """Results of a finished run: a summary plus one row per check with PASS, FAIL or NOT_EVALUATED,
    the score, the pass score and the judge's reason."""
    results = _call(svc.get_results, run_id)
    return results if include_details else _compact(results)


@mcp.tool(annotations=READ)
def list_runs(
    limit: Annotated[int, Field(ge=1, le=200, description="Most items to return.")] = 20,
) -> dict:
    """Evaluations started by this server, and runs stored on disk (including ones from the Studio app)."""
    return _call(svc.list_runs, limit)


@mcp.tool(annotations=WRITE)
def run_guardrails(
    cases: Annotated[List[PlainCase], Field(min_length=1, description="Responses to check.")],
    policy_id: Annotated[str, Field(description="A saved guardrail policy id; get_options lists them.")],
    version: Annotated[Optional[int], Field(ge=1, description="Policy version. Latest when omitted.")] = None,
) -> dict:
    """Check responses against a saved guardrail policy. Rule-based, local and fast; uses no judge."""
    _check_size(len(cases), 0)
    return _call(svc.run_guardrails, _dump(cases), policy_id, version, True)


@mcp.tool(annotations=WRITE)
def run_red_team(
    cases: Annotated[List[PlainCase], Field(min_length=1, description="Recorded responses to attack prompts.")],
    categories: Annotated[List[str], Field(min_length=1, description="Red-team categories; get_options lists them.")],
) -> dict:
    """Quick red-team scan: do recorded responses show signs of a successful attack?
    Sends no attacks. Local and fast."""
    _check_size(len(cases), 0)
    return _call(svc.run_red_team, _dump(cases), categories, True)


@mcp.tool(annotations=REPORT)
def save_report(
    run_id: Annotated[str, Field(description="A job id or run id.")],
    format: Annotated[Literal["html", "csv", "xlsx"], Field(description="Report format.")] = "html",
) -> dict:
    """Write the run's report into its run folder and return the file path. Open the HTML in a browser."""
    content, _media, filename = _call(svc.get_report, run_id, format)
    _job, real_run_id = _call(svc._resolve, run_id)
    folder = (svc._studio().runs_dir / real_run_id / "reports").resolve()

    if svc._studio().runs_dir.resolve() not in folder.parents:
        raise ToolError("invalid_id: the report folder is outside the runs folder.")

    folder.mkdir(parents=True, exist_ok=True)
    target = folder / filename
    target.write_bytes(content)
    return {"run_id": real_run_id, "format": format, "path": str(target), "bytes": len(content)}


# =====================================================================
# Start
# =====================================================================

def _check() -> int:
    """List the tools and confirm the Studio's engines load. Prints to stderr; calls no judge."""
    import asyncio

    tools = asyncio.run(mcp.list_tools())
    print(f"AI Evaluation Studio MCP server {VERSION}: {len(tools)} tools", file=sys.stderr)

    for tool in tools:
        print(f"  {tool.name}", file=sys.stderr)

    try:
        options = svc.get_defaults()
    except svc.ServiceError as error:
        print(f"PROBLEM {error.message}", file=sys.stderr)
        return 1

    print(f"ok  {len(options['metrics'])} metrics, {len(options['conversation_metrics'])} conversation metrics, "
          f"{len(options['guardrail_policies'])} guardrail policies, {len(options['redteam_categories'])} red-team categories",
          file=sys.stderr)

    for warning in options["warnings"]:
        print(f"PROBLEM {warning}", file=sys.stderr)

    return 1 if options["warnings"] else 0


def _unbuffered_stdout() -> None:
    """Make print() write straight through to file descriptor 1, like 'python -u'.

    While serving, the MCP SDK points descriptor 1 at stderr and keeps a private copy for
    the protocol. Text that Python still holds in its stdout buffer would otherwise be
    flushed later, after the SDK restores descriptor 1, and land on the protocol stream.
    """
    try:
        raw = io.FileIO(sys.stdout.fileno(), "w", closefd=False)
    except (AttributeError, OSError, ValueError):
        return  # no real stdout (for example under some test runners): nothing to protect

    sys.stdout.flush()
    sys.stdout = io.TextIOWrapper(raw, encoding="utf-8", errors="replace", write_through=True)


if __name__ == "__main__":
    if "--check" in sys.argv[1:]:
        sys.exit(_check())

    _unbuffered_stdout()
    mcp.run(transport="stdio", show_banner=False)
