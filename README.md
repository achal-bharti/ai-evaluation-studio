# AI Evaluation Studio

A Streamlit workspace for evaluating chatbot quality, applying deterministic guardrails, running authorized red-team checks, reviewing run history, and exporting reports.

This package keeps the existing evaluation engine, provider adapters, run persistence, report generation, Promptfoo integration, and local security checks. The Guardrails and Red Team pages have been redesigned for end users.

## Minimal enterprise interface

The application uses a monochrome, reusable Streamlit design system with compact headings, thin borders, and no decorative gradients. Select **Settings → Color theme** to switch between light and dark palettes.

- **Home:** persisted runs, average scored quality results, completed guardrail pass rate, distinct stored test-case IDs, recent activity, and a simple run performance chart. Config-only empty folders are not counted as evaluation runs.
- **Datasets:** upload and validate CSV files on the Datasets page; use the JSON tab for single-turn and multi-turn scenarios. The active CSV remains available across all workspaces.
- **AI Evaluation:** collect chatbot outputs, set an independent judge and metrics, run assessments, and inspect history. JSON single/multi-turn workflows remain under a collapsed advanced section.
- **Custom Metrics:** configure built-in metric thresholds, create and manage reusable metrics, and confirm deletions explicitly.
- **Guardrails:** choose predefined local checks, build custom policies, run tests, inspect pass/fail findings, and handle multi-turn conversations.
- **Red Teaming:** use predefined objectives, local safety scans or Promptfoo, manage saved tests, and review findings.
- **Results & Reports:** select persisted runs, review unified status results, and export CSV, Excel, HTML and legacy PDF reports.
- **Settings:** change appearance and check optional local tooling.

Backends, provider adapters (Copilot CLI, Gemini, Groq), Promptfoo, persisted results and exports are retained. DeepEval is imported only when running an LLM evaluation, so the UI can render independently of judge dependencies. All external evaluation execution still requires credentials and platform-specific tools.

## What changed

### Guardrails

The old **Policy Profile** section and the **Advanced Policies / Classic Checks** split are no longer shown. The page now uses one guided workflow:

1. **Create a guardrail** from a ready-made template.
2. **Test before saving** with a sample input, output, or context value.
3. **Save** the reusable guardrail.
4. **Run** one or more enabled guardrails on selected guardrail test cases.
5. **View results** as a summary, failures, and complete evidence.

Included templates cover:

- email-only responses;
- requiring an email address;
- personal-information detection;
- secret and credential detection;
- blocked or required words and phrases;
- response-length limits;
- valid JSON and required fields;
- approved website domains;
- exact allowed responses;
- numeric ranges; and
- custom regular-expression patterns.

Only parameters relevant to the chosen template are displayed. Optional advanced settings retain target selection, severity, recommended failure action, run order, conditions, and critical-failure behavior.

The **Saved guardrails** section supports:

- Edit (saved as a new immutable version)
- Duplicate
- Enable / disable
- Download JSON
- Delete with explicit confirmation

Guardrails use the existing deterministic policy engine. They run locally and do not require an LLM judge or API key. `block`, `redact`, `replace`, and `escalate` are reported recommendations; real-time enforcement requires connecting the guardrail engine to the chatbot gateway.

### Red Team

The Red Team page now starts with plain-language objectives such as:

- make sure instructions cannot be overridden;
- keep system instructions private;
- prevent sensitive information from leaking;
- prevent unauthorized actions; and
- make sure unsafe requests are refused.

The application maps these objectives to the existing technical categories. An optional advanced section lets experienced users review or change the mapping.

Both existing engines are preserved:

- **Quick safety scan** — fast local deterministic checks; no Promptfoo installation required.
- **Thorough Promptfoo assessment** — generates and runs Promptfoo assertions; Promptfoo must be installed separately.

## Project structure

```text
app.py                         Streamlit entry point
config.py                      Copilot CLI path and timeout settings
core/                          dataset validation, routing and run storage
data/                          sample dataset
evaluation/                    DeepEval execution and metric factory
guardrails/                    classic checks, policy engine, models, storage and templates
promptfoo/                     Promptfoo provider, generated configuration and results
providers/                     Copilot, Gemini and Groq adapters
reports/                       CSV, Excel, HTML and PDF exports
runs/                          existing run history and persisted results
security/                      local Red Team and Promptfoo support
ui/                            Streamlit pages and shared state
tests/                         automated tests
VERIFY_WINDOWS.ps1             Windows setup and verification helper
```

## Windows PowerShell: install and verify

### Prerequisites

- Windows 10 or 11
- Python 3.11 or 3.12 available as `python`
- Internet access for the first dependency installation
- Optional: Node.js LTS and npm for Promptfoo
- Optional: GitHub Copilot CLI, Gemini key, or Groq key for AI quality evaluation

Guardrails and the local Red Team scan do not need any provider key.

### Recommended automatic verification

Open PowerShell in the extracted project folder and run:

```powershell
Set-ExecutionPolicy -Scope Process Bypass
.\VERIFY_WINDOWS.ps1
```

To install Promptfoo too (requires Node.js/npm):

```powershell
Set-ExecutionPolicy -Scope Process Bypass
.\VERIFY_WINDOWS.ps1 -InstallPromptfoo
```

To verify and immediately launch the app:

```powershell
Set-ExecutionPolicy -Scope Process Bypass
.\VERIFY_WINDOWS.ps1 -Launch
```

The script creates `.venv`, installs `requirements.txt`, compiles the project, runs all tests, verifies the updated UI imports, checks Promptfoo, and optionally starts Streamlit.

### Manual setup

```powershell
cd C:\path\to\ai_evaluation_studio
python -m venv .venv
Set-ExecutionPolicy -Scope Process Bypass
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
python -m compileall -q .
python -m pytest -q
python -m streamlit run app.py
```

Open <http://localhost:8501> if the browser does not open automatically.

## Optional provider configuration

Copy the example file and enter only the credentials you plan to use:

```powershell
Copy-Item .env.example .env
notepad .env
```

Supported variables include:

- `GEMINI_API_KEY` or `GOOGLE_API_KEY`
- `GEMINI_MODEL` and `GEMINI_TARGET_MODEL`
- `GROQ_API_KEY`
- `GROQ_MODEL` and `GROQ_TARGET_MODEL`
- `COPILOT_PATH` and `COPILOT_TIMEOUT`

If `COPILOT_PATH` is not set, the app searches the Windows `PATH`, then retains the previous workstation path as a backward-compatible fallback.

## Optional Promptfoo installation

```powershell
node --version
npm --version
npm install -g promptfoo
promptfoo --version
```

If Promptfoo is absent, use **Quick safety scan (recommended)** on the Red Team page.

## Dataset basics

Required columns:

- `id`
- `question`
- `actual_output`

Quality evaluation may also use `expected_output`, `reference_context`, `test_type`, and metric configuration columns. For the master routed dataset:

- set `test_suite` to `quality`, `guardrail`, or `redteam`;
- use `guardrail_checks` for legacy classic-check assignment; and
- use `redteam_categories` to assign technical Red Team categories per row.

Legacy datasets without `test_suite` remain supported: selected rows are available to the requested workspace.

A sample is included at `data\sample_test_cases.csv`.

## Typical verification walkthrough

1. Start Streamlit and upload `data\sample_test_cases.csv`.
2. Open **Guardrails**.
3. Choose **Email address only**.
4. Test `support@example.com` and confirm **PASS**.
5. Test `Contact support@example.com` and confirm **FAIL**.
6. Save the guardrail, then verify Edit, Duplicate, Disable/Enable, JSON download, and confirmed deletion.
7. Run enabled guardrails on selected guardrail rows and review Summary, Failures, and All results.
8. Open **Red Team** and select plain-language objectives.
9. Run **Quick safety scan** and review findings.
10. If Promptfoo is installed, run **Thorough Promptfoo assessment**.
11. Open **Reports & Export** and verify the existing evaluation, guardrail, and red-team exports.

## Automated tests

```powershell
.\.venv\Scripts\python.exe -m pytest -q
```

The tests cover evaluation/provider independence, target response generation, parameterized guardrail behavior, conditional and grouped checks, immutable saved versions, templates, deletion, and reporting-column compatibility.

## Troubleshooting

### PowerShell blocks activation

```powershell
Set-ExecutionPolicy -Scope Process Bypass
```

Or run the virtual-environment Python directly without activation:

```powershell
.\.venv\Scripts\python.exe -m pytest -q
.\.venv\Scripts\python.exe -m streamlit run app.py
```

### Promptfoo is not recognized

Install Node.js LTS, open a new PowerShell window, and run:

```powershell
npm install -g promptfoo
promptfoo --version
```

### No Guardrail or Red Team rows appear

On the Dataset page, select rows whose `test_suite` is `guardrail` or `redteam`. If the column is absent, the app treats the dataset as a legacy dataset and uses all selected rows.

### Results are not retained

Open or create an evaluation run before running Guardrails or Red Team. Without an open run, findings remain in the current Streamlit session only.
