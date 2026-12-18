# AI Evaluation Studio - local MCP server

`mcp_server.py` lets an AI assistant (Claude Desktop, an MCP-capable agent such as
Barko, VS Code and others) evaluate recorded chatbot responses with the Studio's
engines. It is built with **FastMCP** and runs over **stdio**: the assistant starts it
as a subprocess, and nothing listens on a network port.

It uses the same `studio_service.py` as the REST API, so runs, results and reports are
identical, and they appear in the Studio's Run History.

| | REST API (`api.py`) | MCP server (`mcp_server.py`) |
|---|---|---|
| Caller | Any program, over HTTP | An AI assistant or MCP client, over stdio |
| Started by | You or Barko (`python api.py --port ... --token-file ...`) | The client, automatically |
| Security | Token + this computer only | Only the program that started it can talk to it |
| Choosing calls | The program decides | The assistant decides, from the tool descriptions |

---

## 1. Install (once)

```powershell
cd D:\ai_evaluation_studio
.venv\Scripts\Activate.ps1
pip install -r requirements-mcp.txt
python make_requirements.py        # record fastmcp in requirements.txt
```

## 2. Check it

```powershell
python mcp_server.py --check
python -m pytest tests\test_mcp_server.py -q
```

`--check` lists the 9 tools and confirms the Studio's engines load. It calls no judge.
It must not print any `PROBLEM` line.

Optional, to click through the tools in a browser (needs Node.js):

```powershell
fastmcp dev inspector mcp_server.py
```

## 3. Connect an assistant

Always point the client at your project's **own Python** (`.venv\Scripts\python.exe`),
with **full paths**. The server switches to its own folder at start, so the client's
working folder does not matter.

### Claude Desktop

Edit `%APPDATA%\Claude\claude_desktop_config.json` (a ready example is in
`examples\claude_desktop_config.json`):

```json
{
  "mcpServers": {
    "ai-evaluation-studio": {
      "command": "D:\\ai_evaluation_studio\\.venv\\Scripts\\python.exe",
      "args": ["D:\\ai_evaluation_studio\\mcp_server.py"]
    }
  }
}
```

Use double backslashes, and no comments or trailing commas (it must be valid JSON).
Then quit Claude Desktop completely (from the system tray) and open it again.

Do **not** use `fastmcp install claude-desktop` for this project: it starts the server
with `uv run --with fastmcp`, a temporary environment that has FastMCP but not the
Studio's packages (DeepEval, pandas and so on), so the engines would not load.

### Other MCP clients (VS Code, Barko's agent, ...)

Every MCP client needs the same two things:

- **command:** `D:\ai_evaluation_studio\.venv\Scripts\python.exe`
- **arguments:** `D:\ai_evaluation_studio\mcp_server.py`
- **transport:** stdio

### Barko

- **If Barko's agent can use MCP servers:** add the Studio with the command and
  arguments above. Its agent can then call `start_evaluation_from_file` with the JSON
  dataset it created, poll `get_run_status`, and read `get_results`.
- **If Barko is Python code without an AI choosing tools:** use FastMCP's client, as in
  `examples\mcp_client.py`:

  ```powershell
  python examples\mcp_client.py path\to\barko_dataset.json --metrics Correctness,Relevancy
  ```

- **If Barko runs a fixed pipeline (collect, evaluate, report):** the REST API is
  simpler, and supports any language. See `README_API.md`.

---

## Tools

| Tool | What it does | Speed |
|---|---|---|
| `get_options` | Metrics (with pass scores and required fields), conversation metrics, judges, guardrail policies, red-team categories | instant |
| `start_evaluation` | Start judging single-turn `cases` and/or multi-turn `conversations`. Returns a job id | starts at once, runs for minutes |
| `start_evaluation_from_file` | Same, from a unified JSON dataset (for example from Barko). Single-turn and multi-turn are told apart by `mode`; guardrail and red-team cases are skipped and counted | as above |
| `get_run_status` | State (`queued`, `running`, `completed`, `failed`), progress and summary, plus the next step | instant |
| `get_results` | One short row per check: PASS / FAIL / NOT_EVALUATED, score, pass score, reason. `include_details` returns every column | instant |
| `list_runs` | Jobs from this server and runs stored on disk | instant |
| `run_guardrails` | Check responses against a saved guardrail policy | seconds, no judge |
| `run_red_team` | Quick red-team scan of recorded responses | seconds, no judge |
| `save_report` | Write the HTML, CSV or Excel report to `runs\<run id>\reports\` and return the path | seconds |

The server tells the assistant how to use them: start an evaluation, poll about every
30 seconds, then fetch results. Evaluations run in the background, because one check
takes around half a minute with the Copilot judge.

Example requests an assistant handles well:

- "Evaluate D:\data\barko_run.json and tell me which cases failed."
- "Check these three answers for Correctness and Relevancy, pass at 0.8: ..."
- "Run the email_only_starter guardrail on these responses."
- "Save the HTML report for that run."

---

## Settings

Set these in the client's `env` block, or in the environment that starts the server.

| Variable | Default | Meaning |
|---|---|---|
| `STUDIO_MCP_MAX_ITEMS` | `50` | Most cases plus conversations one tool call may evaluate. Limits judge spend |
| `STUDIO_MCP_LOG_LEVEL` | `INFO` | Log detail. Logs go to stderr (the client's MCP log) |

Judge keys (Gemini, Groq) come from the same environment variables the Studio uses.

---

## How it stays safe

- **Recorded responses only.** No chatbot is contacted and no attacks are sent.
- **stdout carries only MCP messages.** The SDK points descriptor 1 at stderr while
  serving, and the server makes Python's stdout unbuffered, so prints from DeepEval,
  LangSmith or child processes such as the Copilot CLI go to the log, never into the
  protocol. A test starts the real server and checks this.
- **Clear errors.** Expected problems come back as messages such as
  `missing_fields: ...`; unexpected errors are reported without internal details.
- **Bounded work.** One evaluation at a time, `STUDIO_MCP_MAX_ITEMS` per call, dataset
  files up to 20 MB.

## Limits

- The REST API and the MCP server are separate processes, and each allows one
  evaluation at a time. If both are used at once, two evaluations can run together.
- Jobs live in the server's memory. Most clients stop the server when they close; a
  running evaluation is then lost, but finished runs stay on disk.
- Conversations are judged by GitHub Copilot CLI only, once per metric.
- Scores are AI judgments, not verified accuracy. NOT_EVALUATED means a check could not
  be judged; it is not a failure of the chatbot.

## Troubleshooting

| Problem | What to try |
|---|---|
| The assistant does not show the tools | Check the config paths and JSON, then quit the client fully and reopen it. Run `python mcp_server.py --check`. |
| `engine_unavailable` | The client is not using the project's `.venv` Python. Fix `command`. |
| `busy` | An evaluation is still running. Ask the assistant to check its status. |
| `missing_fields` | The cases lack data a metric needs (for example `expected_output`). |
| `too_many_items` | Split the dataset, or raise `STUDIO_MCP_MAX_ITEMS`. |
| Where are the logs? | In the client's MCP log (stderr). For Claude Desktop, see its logs folder. |
