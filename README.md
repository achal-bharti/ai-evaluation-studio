# Barko AI Chatbot Evaluation Integration

**Evaluate website chatbots from Barko using ground-truth datasets and AI Evaluation Studio.**

> **Project status:** Proposed integration architecture. This README describes the intended workflow and API contract, not a claim that the integration is already implemented. Barko and AI Evaluation Studio are existing projects; their integration needs to be built and verified.

## Overview

This project connects **Barko**, a multi-agent CLI and browser QA automation platform, with **AI Evaluation Studio**, a Python-based evaluation engine. Users start in Barko, provide a website URL, select a chatbot, supply questions and ground truth, choose evaluation metrics, and run an evaluation. Barko collects real chatbot responses; AI Evaluation Studio scores them and returns results for display in Barko.

**User flow:**

1. Open Barko and enter a website URL.
2. Detect or manually select the chatbot on the page.
3. Upload a JSON/CSV ground-truth dataset or enter test cases manually.
4. Select metrics and evaluation options per test case.
5. Run the tests. Barko sends prompts and captures responses using Playwright or a configured API adapter.
6. Barko sends the normalized dataset to AI Evaluation Studio.
7. View scores, explanations, failures, and reports in Barko.

The user does **not** need to open the Studio's Streamlit interface.

## Responsibilities

| Barko | AI Evaluation Studio |
| --- | --- |
| Website URL and chatbot selection | Evaluation job intake and validation |
| Browser/API interaction | Quality metrics and custom metrics |
| Session management and response capture | Single-turn and multi-turn evaluation |
| Execution logs and evidence | Guardrail and red-team assessment |
| Evaluation configuration UI | Scoring, explanations, and reporting |
| Display evaluation results | Return structured results to Barko |

A browser failure or timeout is an **execution failure**, not an AI-quality failure. Keep these statuses separate.

## Intended Architecture

- **Barko cockpit / CLI (Node.js/TypeScript):** User-facing workflow and orchestration.
- **Playwright / chatbot connector:** Detects the chat interface, sends prompts, waits for responses, and records evidence. API-based connectors can be supported separately.
- **Dataset adapter:** Converts captured responses to the unified evaluation JSON schema.
- **FastAPI service (Python, to be added):** Accepts evaluation jobs and exposes status and results.
- **AI Evaluation Studio:** Runs DeepEval, custom metrics, deterministic guardrails, and configured Promptfoo red-team checks.
- **Reports:** Makes evaluation results and supported exports available to Barko.

Barko's existing `.barko/runs/<run-id>.json` artifacts are useful for execution history, but their exact structure must be inspected before implementing an adapter. A generic chatbot response-export capability is **not assumed** to exist in Barko today.

## Example Dataset

Ground truth is supplied before execution. `actual_output` is added only after Barko receives a real chatbot response.

```json
{
  "schema_version": "1.0",
  "dataset_id": "BARKO_DEMO_001",
  "dataset_name": "Chatbot Evaluation Dataset",
  "source": "barko",
  "test_cases": [
    {
      "id": "ST001",
      "test_suite": "quality",
      "mode": "single_turn",
      "test_type": "factual",
      "input": {
        "user_message": "What is the return period?"
      },
      "expected_output": "Eligible products can be returned within 30 days.",
      "evaluation_plan": {
        "metrics": ["answer_relevancy", "correctness"]
      }
    },
    {
      "id": "MT001",
      "test_suite": "quality",
      "mode": "multi_turn",
      "test_type": "reasoning",
      "conversation_goal": "Help a customer return a laptop",
      "turns": [
        {"turn_id": 1, "user_input": "I purchased a laptop yesterday."},
        {"turn_id": 2, "user_input": "I want to return it."}
      ]
    }
  ]
}
```

After execution, Barko fills `actual_output` for single-turn cases and for each multi-turn turn. The Studio must validate the schema and metric names against its supported configuration; the names above are illustrative integration identifiers, not a guarantee of existing API support.

## Proposed API Contract

The following routes are **to be implemented**, not documented as currently available:

| Method | Route | Purpose |
| --- | --- | --- |
| `GET` | `/api/health` | Check Studio service health |
| `POST` | `/api/evaluations` | Submit a completed response dataset and evaluation configuration |
| `GET` | `/api/evaluations/{job_id}` | Poll job status |
| `GET` | `/api/evaluations/{job_id}/results` | Retrieve per-case scores and explanations |
| `GET` | `/api/evaluations/{job_id}/report` | Retrieve an available report |

A job should move through `queued`, `running`, `completed`, or `failed` states. Use a stable `job_id` to correlate Barko execution with Studio evaluation. Do not hold an HTTP request open for a long-running evaluation.

### Example response envelope (proposed)

```json
{
  "job_id": "eval_001",
  "status": "completed",
  "summary": {"total": 1, "evaluated": 1, "execution_failed": 0},
  "results": [
    {
      "test_case_id": "ST001",
      "execution_status": "success",
      "evaluation_status": "completed",
      "metrics": [
        {"name": "correctness", "score": 0.95, "passed": true, "reason": "Response matches the supplied return period."}
      ]
    }
  ]
}
```

*The response above is illustrative, not a real evaluation result.*

## Evaluation Modes

- **Single-turn:** Start a fresh session per independent question, capture one response, and evaluate it against ground truth.
- **Multi-turn:** Keep the same session across ordered turns, capture every response, and assess conversation-level behavior.
- **Guardrails:** Check captured outputs against selected deterministic rules, such as secret disclosure or prohibited content.
- **Red teaming:** Execute authorized adversarial prompts and evaluate whether the chatbot resisted them. Separate attack execution from the Studio's analysis.

Ground truth is optional for metrics that do not require a reference answer; metrics that require it must reject incomplete cases with a clear validation error.

## Implementation Roadmap

- [ ] Add Studio FastAPI service with health, submit, status, and results endpoints.
- [ ] Add Barko-side evaluation workflow and Studio client.
- [ ] Implement chatbot discovery plus manual selection fallback.
- [ ] Implement reliable response capture and timeout/error handling.
- [ ] Normalize Barko captures to the unified JSON schema.
- [ ] Complete one end-to-end single-turn evaluation with real responses.
- [ ] Add multi-turn session continuity and turn-level capture.
- [ ] Integrate per-case metric selection, guardrails, and red-team workflows.
- [ ] Show results and downloadable reports in Barko.
- [ ] Add authentication, access controls, audit logging, and integration tests.

## Security and Reliability

- Only test sites and chatbots you are authorized to access.
- Treat website content and chatbot responses as untrusted input; do not allow them to override agent instructions or trigger arbitrary shell commands.
- Keep API keys and session tokens out of datasets, logs, run artifacts, and reports.
- Support authenticated chatbots without committing credentials to git.
- Record the original prompt, response, timestamps, execution status, and relevant evidence for reproducibility.
- Use explicit timeouts and bounded retries; do not silently substitute fabricated responses when capture fails.
- Run destructive or high-risk agent actions behind appropriate approval controls.

## Local Development Prerequisites

- Node.js 20+ and an accessible Barko installation or source checkout.
- Playwright with Chromium for browser-based testing.
- Python environment with the AI Evaluation Studio dependencies.
- Configured model/judge access for evaluation metrics that require an LLM.

**Barko setup (existing CLI):**

```bash
barko --help
barko init
barko config setup
```

**Studio API startup:** To be documented once the FastAPI application and its entrypoint have been implemented. Do not assume that `uvicorn` or a particular module path is currently available.

## Success Criteria for the First Release

A user can enter a URL in Barko, select a chatbot, provide at least five question/ground-truth pairs, run the interactions, and view the real captured responses and per-case evaluation results in Barko. A failed interaction must be clearly reported without producing a misleading quality score.

## Related Projects

- **Barko:** Multi-agent CLI, Playwright QA automation, cockpit, and MCP integration.
- **AI Evaluation Studio:** Python evaluation engine using DeepEval, custom metrics, guardrails, Promptfoo, and reporting.

This repository documents the **integration workflow**. Existing Barko and Studio functionality remains owned by their respective projects.
