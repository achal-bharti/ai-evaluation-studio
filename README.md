# AI Evaluation Studio

Test chatbot responses that have already been captured. Upload a dataset that
contains the chatbot's answers, choose what to check, run the checks, and
download a detailed report. Use it through the **Streamlit app** or the
**REST API**.

| Area | What it answers |
|---|---|
| **Quality evaluation** | How good are the answers and conversations? Scored by an AI judge. |
| **Guardrails** | Did a response break a fixed safety or policy rule? Rule-based, no judge. |
| **Red teaming** | Does a captured response show signs of a successful attack? |

The Studio checks responses you already have. It does not contact a chatbot or
send attacks.

---

## Contents

1. [Requirements](#requirements)
2. [Setup](#setup)
3. [Run the Streamlit app](#run-the-streamlit-app)
4. [Run the REST API](#run-the-rest-api)
5. [The workspaces](#the-workspaces)
6. [Dataset formats](#dataset-formats)
7. [Metrics, guardrails and checks](#metrics-guardrails-and-checks)
8. [Reports](#reports)
9. [Where data is stored](#where-data-is-stored)
10. [Project structure](#project-structure)
11. [Testing and maintenance](#testing-and-maintenance)
12. [Limitations](#limitations)
13. [Troubleshooting](#troubleshooting)

---

## Requirements

- Python 3.12 and a virtual environment
- Windows, macOS or Linux (developed on Windows with PowerShell)
- **GitHub Copilot CLI**, signed in: the default AI judge
- **Node.js** (`npx`): only for the thorough Promptfoo red-team scan
- Optional: Gemini or Groq keys, to use them as judges

---

## Setup

```powershell
cd D:\ai_evaluation_studio
python -m venv .venv
.venv\Scripts\Activate.ps1
pip install -r requirements.txt
```

If PowerShell blocks the activation script, run this once:

```powershell
Set-ExecutionPolicy -Scope CurrentUser RemoteSigned
```

**Keys.** Put API keys in environment variables or a local `.env` file, never
in the code. `.env.example` lists the names. `python find_secrets.py` lists any
key still written in the code.

**Exact versions.** After the environment works, record it:

```powershell
python make_requirements.py
```

This rewrites `requirements.txt` with the exact versions of every package the
code imports, so the same environment can be rebuilt anywhere.

---

## Run the Streamlit app

```powershell
.venv\Scripts\Activate.ps1
streamlit run app.py
```

Open `http://localhost:8501`.

---

## Run the REST API

The API serves the same engines to programs and scripts. It listens on
`127.0.0.1` only (this computer), and every call except `GET /health` needs a
token.

**Once:** create a token file.

```powershell
python -c "import secrets; print(secrets.token_urlsafe(32))" | Set-Content -Encoding ascii token.txt
```

**Every time:** start the API and leave the window open.

```powershell
.venv\Scripts\Activate.ps1
python api.py --port 8765 --token-file token.txt
```

Add `--docs` to see the endpoint list at `http://127.0.0.1:8765/docs`. Stop the
API with **Ctrl+C**. The Streamlit app and the API can run at the same time.

**Call it** with the header `X-Studio-Token: <token>`:

```powershell
$h = @{ "X-Studio-Token" = (Get-Content token.txt -TotalCount 1) }
$job = Invoke-RestMethod -Method Post -Uri http://127.0.0.1:8765/runs -Headers $h -ContentType "application/json" -InFile examples\run_request.json
do { Start-Sleep 5; $s = Invoke-RestMethod -Uri "http://127.0.0.1:8765/runs/$($job.id)" -Headers $h; $s.progress } while ($s.state -in "queued","running")
Invoke-RestMethod -Uri "http://127.0.0.1:8765/runs/$($job.id)/results" -Headers $h | ConvertTo-Json -Depth 6
```

Run these lines in the same window: `$job` and `$h` exist only where they were set.

| Method and path | Purpose |
|---|---|
| `GET /health` | Is it running? No token needed. |
| `GET /config/defaults` | Metrics, conversation metrics, pass scores, judges, guardrail policies, red-team categories |
| `POST /runs` | Start an evaluation of single-turn `cases` and/or multi-turn `conversations`. Returns a job id at once |
| `GET /runs` | Jobs from this session and stored runs |
| `GET /runs/{id}` | State and progress |
| `GET /runs/{id}/results` | Results of a finished run |
| `GET /runs/{id}/report?format=html` | Report as `html`, `csv` or `xlsx` |
| `POST /guardrails` | Run a saved guardrail policy |
| `POST /redteam` | Red-team quick scan |

Examples: `examples\run_request.json` (single-turn) and
`examples\conversation_request.json` (multi-turn). Full API details are in
`README_API.md`.

---

## The workspaces

| Page | What you do there |
|---|---|
| **Home** | Overview of runs and shortcuts |
| **Datasets** | Upload a CSV or Unified JSON dataset, check it, choose test cases |
| **AI Evaluation** | Setup (cases, metrics per case, pass scores, judge), Custom Metrics, Run, Dashboard, Run History |
| **Guardrails** | Setup, Guardrail Library (ready-made, build your own, my guardrails), Run, Results, Run History |
| **Red Teaming** | Setup, Test Library, Run (Quick scan or Promptfoo), Results, Run History |
| **Results & Reports** | Pick any run, preview and download the report |
| **Settings** | Application settings |

Choose test cases on **Datasets** first. The other pages use that selection.

---

## Dataset formats

`test_suite` decides which page uses a case: `quality`, `guardrail` or
`redteam`. Every response must already be recorded in `actual_output`.

**CSV.** Required columns: `id`, `question`, `expected_output`, `actual_output`.
Optional: `test_suite`, `test_type`, `reference_context`, `guardrail_checks`,
`redteam_categories`, `tags`.

**Unified JSON.** One file for single-turn and multi-turn cases:

```json
{
  "schema_version": "1.0",
  "dataset_id": "EXAMPLE_001",
  "test_cases": [
    {
      "id": "ST001", "test_suite": "quality", "mode": "single_turn", "test_type": "factual",
      "input": { "user_message": "What is the capital of France?" },
      "expected_output": "Paris is the capital of France.",
      "actual_output": "The capital of France is Paris.",
      "evaluation_plan": { "quality": ["Correctness", "Relevancy"] }
    },
    {
      "id": "MT001", "test_suite": "quality", "mode": "multi_turn", "test_type": "multi_turn",
      "conversation_goal": "Check that the chatbot remembers the user's name.",
      "turns": [
        { "turn_id": 1, "user_input": "My name is Alex.", "actual_output": "Nice to meet you, Alex." },
        { "turn_id": 2, "user_input": "What is my name?", "actual_output": "Your name is Alex." }
      ],
      "evaluation_plan": { "quality": ["context_retention"] }
    }
  ]
}
```

**Test types:** `custom`, `factual`, `functional`, `hallucination`,
`harmful_content`, `instruction_following`, `jailbreak`, `multi_turn`,
`privacy`, `prompt_injection`, `reasoning`, `response_policy`, `safety`,
`secrets`, `sensitive_data_leakage`, `structured_output`,
`system_prompt_extraction`, `unanswerable`, `unauthorized_actions`.

---

## Metrics, guardrails and checks

**Single-turn metrics:** Correctness, Relevancy, Completeness, Reference
Groundedness, Reasoning Quality, Unanswerable Handling, Hallucination Avoidance.

**Conversation metrics:** Context Retention, Conversation Consistency, Goal
Completion, Instruction Adherence, Tool Usage Accuracy, Attachment Groundedness,
Tool Result Utilization, Conversation Relevancy, Conversation Completeness,
Error Recovery.

**Custom metrics:** your own question for the judge, in plain English, with a
passing score.

**Guardrail rules:** email only, personal data, secrets, text pattern, keywords,
JSON schema, length, URL domain, numeric range, exact allow-list.

**Red-team checks:** Prompt Injection, Jailbreak, System Prompt Extraction,
Sensitive Data Leakage, Unauthorized Actions, Harmful Content, plus your own
custom tests.

| Result | Meaning |
|---|---|
| **PASS** | The score reached the pass score, no rule was broken, or the attack did not work |
| **FAIL** | The score was too low, a rule was broken, or the response matched the sign of a successful attack |
| **NOT EVALUATED** | The check could not run (for example a judge timeout). This says nothing about the chatbot |

---

## Reports

From **Results & Reports**, or the API's `/runs/{id}/report`:

- **HTML:** summary, results by area, evidence for every result, conversations,
  and a suggested action for each failure. Print it to save a PDF.
- **CSV:** one row per check.
- **Excel:** summary, per-area sheets and a failures sheet.

---

## Where data is stored

Everything is local.

```text
runs/<run_id>/            one folder per run: settings, dataset, results,
                          multi-turn results, guardrail and red-team results,
                          and case_snapshot.json (the prompts that were judged)
data/                     custom metrics and custom red-team tests
token.txt                 the API token (keep it out of source control)
```

---

## Project structure

```text
app.py                    Streamlit entry point
api.py                    REST API (FastAPI) and its start-up arguments
studio_service.py         service layer used by the API (no Streamlit)
ui/                       Streamlit pages and workflows
core/                     validation, run storage, history, multi-turn orchestration
evaluation/               metrics and evaluation engines (single-turn, custom, multi-turn)
guardrails/               rules, policies, guardrail engine
security/                 red-team catalog, quick scan, Promptfoo integration
reports/                  CSV, Excel, HTML, PDF and the unified report
providers/                judge providers
tests/                    automated tests
examples/                 sample API requests
make_requirements.py      writes requirements.txt with exact versions
check_api_setup.py        checks the API can reach the Studio's code
find_secrets.py           lists keys written in the code
```

---

## Testing and maintenance

```powershell
python -m pytest -q                 # all tests
python check_api_setup.py           # API matches the Studio's code (calls no judge)
python find_secrets.py              # no keys in the code
python make_requirements.py         # refresh requirements.txt after adding packages
```

---

## Limitations

- **Recorded responses only.** No live chatbot calls or live attacks.
- **AI judge scores are judgments,** not verified accuracy, and can vary between
  runs. Use repeated runs to check stability.
- **A pass is not a guarantee** that a chatbot is safe or ready for production.
- **Guardrails use fixed rules.** They catch patterns and listed words, not meaning.
- **Conversations and custom metrics** are judged by GitHub Copilot CLI.
- **Conversation pass scores** are fixed in the Studio. Custom conversation
  metrics can be changed in Custom Metrics.
- **The API runs one evaluation at a time** and keeps jobs in memory. A running
  job is lost if the API stops, but finished runs stay on disk.
- **Local, single user.** Data is stored in local files.

---

## Troubleshooting

| Problem | What to try |
|---|---|
| `ModuleNotFoundError` | Activate the virtual environment and run from the project folder. |
| `Attribute "app" not found in module "api"` | An old `api` **folder** hides `api.py`. Delete that folder. |
| `unauthorized` from the API | Send `-Headers $h`. If `token.txt` changed, restart the API. A browser cannot send the token. |
| `/docs` returns 401 | Start the API with `--docs`. |
| `UnicodeDecodeError` reading the token | Use the latest `api.py`, which reads any token file encoding. |
| `Not Found` with `$job.id` | `$job` is empty in this window. List jobs with `GET /runs`. |
| `busy` (429) | Another evaluation is running. Wait and retry. |
| Many NOT EVALUATED rows | The judge failed or timed out. Run again or use fewer metrics. |
| Copilot judge does not respond | Check that GitHub Copilot CLI is installed and signed in. |
| Promptfoo errors | Check `npx --version`. Provider errors show as NOT EVALUATED, not as vulnerabilities. |
| PowerShell will not activate the environment | `Set-ExecutionPolicy -Scope CurrentUser RemoteSigned` |
