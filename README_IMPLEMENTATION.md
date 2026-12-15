# AI Evaluation Studio — Target Response Collection

This package contains complete source files for the next feature. It does not
contain a partial patch.

## Project paths

Copy the files to these exact locations in the existing project:

| Package file | Project destination | Action |
|---|---|---|
| `providers/response_generator.py` | `D:\ai_evaluation_studio\providers\response_generator.py` | Add |
| `ui/response_collection.py` | `D:\ai_evaluation_studio\ui\response_collection.py` | Add |
| `ui/evaluation_page.py` | `D:\ai_evaluation_studio\ui\evaluation_page.py` | Replace |
| `tests/test_response_generator.py` | `D:\ai_evaluation_studio\tests\test_response_generator.py` | Add (recommended) |
| `tests/test_evaluation_independence.py` | `D:\ai_evaluation_studio\tests\test_evaluation_independence.py` | Add (recommended) |

The existing Dataset page, Guardrails page, Red Team page, evaluation engine,
run store, reports, provider judge adapters, and shell do not need replacement.
The replacement Evaluation page imports the new Response Collection component,
so no navigation or shell patch is required.

## What the feature does

1. Keeps the current complete-CSV workflow unchanged.
2. Adds **AI Evaluation → Response Collection** for input containing:
   - `question`
   - `expected_output`
   - optional `reference_context`
   - no `actual_output`
3. Supports CSV upload or editable manual rows.
4. Uses Gemini or Groq as the target chatbot to fill only missing
   `actual_output` values.
5. Never sends `expected_output` to the target model.
6. Writes target provider/model and generation usage metadata into the completed
   dataframe.
7. Saves the completed dataframe in Streamlit session state as the active AI
   Evaluation dataset.
8. Lets the user download the completed CSV.
9. Removes the target provider from judge choices and checks independence again
   immediately before a run.
10. Blocks same-provider resume when a saved generated dataset identifies the
    same provider in `actual_output_provider`.

## Independence matrix

| Target chatbot | Allowed judges |
|---|---|
| Gemini | GitHub Copilot CLI, Groq |
| Groq | GitHub Copilot CLI, Gemini |

Gemini → Gemini and Groq → Groq are not rendered as selectable configurations
for active generated-response datasets. A server-side UI guard also blocks the
run if session state is manipulated.

## Environment variables

The code reuses the existing credentials and model settings:

```text
GEMINI_API_KEY=...
GROQ_API_KEY=...
GEMINI_MODEL=gemini-3.1-flash-lite
GROQ_MODEL=allam-2-7b
```

Optional target-specific model overrides:

```text
GEMINI_TARGET_MODEL=gemini-3.1-flash-lite
GROQ_TARGET_MODEL=allam-2-7b
```

`GOOGLE_API_KEY` is also accepted as a Gemini API-key fallback.

## Input schema

Canonical columns:

```csv
question,expected_output,reference_context
What is the capital of France?,Paris is the capital of France.,European geography
```

Accepted aliases include:

- `prompt` or `input` → `question`
- `expected_answer`, `expected_response`, or `ground_truth` → `expected_output`
- `context`, `reference`, or `retrieval_context` → `reference_context`
- `response`, `output`, or `actual_answer` → `actual_output`

The workflow adds conservative defaults for existing engine fields when absent:

```text
id            Q001, Q002, ...
test_suite    quality
test_type     Functional
test_category Target chatbot response
```

## Session-state contract

The new workflow uses dedicated keys so Guardrails and Red Team retain their
existing dataset behavior:

```text
response_collection_source_df
response_collection_completed_df
evaluation_dataset_override
response_target_provider
response_target_model
```

Only `quality_dataset()` in AI Evaluation gives
`evaluation_dataset_override` priority. The UI provides a button to clear the
override and return to the existing Dataset-page selection.

## Verification

From the project root:

```powershell
python -m py_compile providers\response_generator.py
python -m py_compile ui\response_collection.py
python -m py_compile ui\evaluation_page.py
python -m pytest -q
python -m streamlit run app.py
```

Expected automated-test result:

```text
7 passed
```

## Manual acceptance test

1. Open **AI Evaluation → Response Collection**.
2. Upload a CSV containing `question` and `expected_output`, or enter rows.
3. Select **Gemini**, generate responses, and verify `actual_output` is filled.
4. Open **Setup** and verify the judge list contains only:
   - GitHub Copilot CLI
   - Groq
5. Configure metrics, open **Run**, and complete the evaluation.
6. Repeat with **Groq** as target and verify the judge list contains only:
   - GitHub Copilot CLI
   - Gemini
7. Use the clear-override button and verify the original Dataset-page selection
   is active again.
8. Open Dashboard and Run History to verify the existing results, usage, resume,
   and reporting flow remains intact.
