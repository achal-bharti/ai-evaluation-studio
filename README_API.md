# AI Evaluation Studio REST API

A local API over the Studio's engines, for Barko or any script. It listens on
`127.0.0.1` only, and every call except `GET /health` needs a token.

## Files

| File | What it is |
|---|---|
| `studio_service.py` | Service layer. Plain functions over the Studio's engines, no Streamlit. |
| `api.py` | The FastAPI app and its start-up arguments. |
| `check_api_setup.py` | Checks the API can reach the real Studio code. Calls no judge. |
| `find_secrets.py` | Lists keys written directly in the code. |
| `.env.example` | Names of the environment variables to set. |
| `tests/test_api.py` | 71 tests. They use fake engines and never call a judge. |

## 1. Clean up the Studio (once)

```powershell
# remove the earlier api FOLDER: it hides api.py ("Attribute app not found")
Remove-Item -Recurse -Force api, tests\test_step1.py, tests\test_step2.py -ErrorAction SilentlyContinue

pip install -r requirements-api.txt
pip freeze > requirements.txt        # pins every package at the version that works now

python find_secrets.py               # move each finding to an environment variable
python check_api_setup.py            # must end with "All good"
python -m pytest tests\test_api.py -q
```

`pip freeze` records the exact versions of the environment you have tested. On another
machine, `pip install -r requirements.txt` rebuilds the same environment.

## 2. Start it

Barko chooses the port and the token:

```powershell
python api.py --port 8765 --token-file token.txt
```

Or with uvicorn, passing the token through the environment:

```powershell
$env:STUDIO_API_TOKEN = "<at least 16 characters>"
uvicorn api:app --host 127.0.0.1 --port 8765
```

Make a strong token with: `python -c "import secrets; print(secrets.token_urlsafe(32))"`.
Prefer `--token-file` or the environment variable to `--token`, because other users on
the same computer can see command-line arguments. Add `--docs` to serve `/docs` while testing.

## 3. Call it

Send the header `X-Studio-Token: <token>` (or `Authorization: Bearer <token>`).

| Method and path | Purpose |
|---|---|
| `GET /health` | Is it running? No token needed. |
| `GET /config/defaults` | Metrics, pass scores, judges, guardrail policies, red-team categories |
| `POST /runs` | Start an evaluation. Returns 202 and a job id at once |
| `GET /runs` | Jobs from this session and runs stored on disk |
| `GET /runs/{id}` | State and progress (`queued`, `running`, `completed`, `failed`) |
| `GET /runs/{id}/results` | Results. 409 while the job is still running |
| `GET /runs/{id}/report?format=html` | Report as `html`, `csv` or `xlsx` |
| `POST /guardrails` | Run a saved guardrail policy (fast, local, no judge) |
| `POST /redteam` | Red-team quick scan on recorded responses (fast, local, no judge) |

`{id}` is the job id from `POST /runs` (`job_...`) or a run id from the Studio's Run History.

```powershell
$h = @{ "X-Studio-Token" = (Get-Content token.txt -TotalCount 1) }
$job = Invoke-RestMethod -Method Post -Uri http://127.0.0.1:8765/runs -Headers $h -ContentType "application/json" -InFile examples\run_request.json
do { Start-Sleep 5; $s = Invoke-RestMethod -Uri "http://127.0.0.1:8765/runs/$($job.id)" -Headers $h; $s.progress } while ($s.state -in "queued","running")
Invoke-RestMethod -Uri "http://127.0.0.1:8765/runs/$($job.id)/results" -Headers $h
Invoke-WebRequest -Uri "http://127.0.0.1:8765/runs/$($job.id)/report?format=html" -Headers $h -OutFile report.html
```

Errors always look like `{"error": "busy", "message": "..."}`. Common ones: `401` bad token,
`403` not from this computer, `409` not ready, `422` invalid request, `429` an evaluation is already running.

## Limits

- One evaluation at a time. A second `POST /runs` gets `429` with `Retry-After`.
- Jobs are kept in memory. If the API stops, a running evaluation is lost. Finished runs
  stay on disk and can still be read with their run id.
- `POST /runs` covers single-turn quality cases (the Studio's `run_evaluation`). Multi-turn
  conversations are not in the API yet.
- `POST /guardrails` and `POST /redteam` run in the request, as they are local and quick.
