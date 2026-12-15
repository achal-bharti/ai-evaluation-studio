# Windows PowerShell setup and verification

## 1. Extract and enter the project

```powershell
Expand-Archive -Path .\ai_evaluation_studio_integrated.zip -DestinationPath .\ai_evaluation_studio_integrated -Force
cd .\ai_evaluation_studio_integrated
```

If the ZIP expands into a nested folder, `cd` into the folder containing `app.py`.

## 2. Create an isolated Python environment

Python 3.11 or 3.12 is recommended.

```powershell
py -3.12 -m venv .venv
Set-ExecutionPolicy -Scope Process -ExecutionPolicy Bypass
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
```

If Python 3.12 is not installed, replace `py -3.12` with `py -3.11` or `python`.

## 3. Configure optional providers

Guardrails and local red-team checks need no API key. Copy the template only if you use Gemini, Groq or a custom Copilot CLI path.

```powershell
Copy-Item .env.example .env
notepad .env
```

- Set `GEMINI_API_KEY` to use Gemini as a target chatbot or DeepEval judge.
- Set `GROQ_API_KEY` to use Groq as a target chatbot or DeepEval judge.
- Keep target and judge providers independent for an unbiased evaluation.
- If `copilot.exe` is not on `PATH`, uncomment and set `COPILOT_PATH`.
- Do not commit `.env`.

Promptfoo is optional and uses Node.js:

```powershell
node --version
npm install -g promptfoo
promptfoo --version
```

## 4. Verify the source and guardrails

```powershell
python -m compileall -q .
python -m pytest -q
python .\scripts\verify_guardrails.py
```

The final script must print these decisions:

```text
PASS  support@example.com
FAIL  Contact support@example.com
FAIL  support@example.com, 9876543210
FAIL  https://example.com
Email-Only verification: PASS
```

## 5. Start the application

```powershell
streamlit run app.py
```

Open the local URL shown by Streamlit (normally `http://localhost:8501`).

## 6. Verify the integrated workflow in the UI

1. Upload `data\master_ai_evaluation_dataset.csv` from the sidebar.
2. Select guardrail rows on **Dataset**.
3. Open **Guardrails → Advanced policies**.
4. Load **Email-Only Starter**.
5. In **Preview**, test the four values above.
6. In **Configure**, add conditions, more parameterized rules, and ALL/ANY groups.
7. Select **Save new version** to create an immutable profile version.
8. In **Run audit**, run the policy. If an evaluation run is active, results are saved to `runs\<run_id>\guardrail_results.csv`.
9. Open **Reports & Export** and download the guardrail CSV or combined workbook/report.

## Troubleshooting

- **Activation blocked:** run the `Set-ExecutionPolicy -Scope Process` command above; it changes only the current PowerShell process.
- **Copilot CLI not found:** set `COPILOT_PATH` in `.env` to the full `copilot.exe` path.
- **Gemini/Groq key error:** configure the matching key or choose another provider. Guardrails do not require either key.
- **Promptfoo not found:** install current Node.js, reopen PowerShell, and run `npm install -g promptfoo`.
- **Port 8501 in use:** run `streamlit run app.py --server.port 8502`.
