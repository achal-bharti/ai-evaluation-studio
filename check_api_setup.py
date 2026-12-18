"""Check the API can talk to this project's real Studio code. Calls no judge and changes nothing.

Run from the project folder (next to app.py and api.py):
    python check_api_setup.py
"""

import importlib
import inspect
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT))
problems = []


def ok(message):
    print(f"ok      {message}")


def bad(message):
    problems.append(message)
    print(f"PROBLEM {message}")


def load(module, name=None):
    try:
        mod = importlib.import_module(module)
    except Exception as error:  # noqa: BLE001
        bad(f"cannot import {module}: {type(error).__name__}: {error}")
        return None

    if name is None:
        return mod

    if not hasattr(mod, name):
        bad(f"{module} has no '{name}'")
        return None

    return getattr(mod, name)


def needs(func, label, params):
    if func is None:
        return

    try:
        have = inspect.signature(func).parameters
    except (TypeError, ValueError):
        ok(f"{label} (signature not readable, skipped)")
        return

    takes_kwargs = any(p.kind is inspect.Parameter.VAR_KEYWORD for p in have.values())
    missing = [p for p in params if p not in have and not takes_kwargs]
    (bad if missing else ok)(f"{label}" + (f" is missing parameters: {', '.join(missing)}" if missing else ""))


def has_methods(cls, label, methods):
    if cls is None:
        return

    missing = [m for m in methods if not hasattr(cls, m)]
    (bad if missing else ok)(f"{label}" + (f" has no {', '.join(m + '()' for m in missing)}" if missing else ""))


print(f"Project folder: {ROOT}\n")

# 1. files
if (ROOT / "api").is_dir():
    bad("an 'api' FOLDER exists next to api.py. Python loads the folder instead of api.py "
        "('Attribute app not found'). Delete or rename the api folder from the earlier steps.")

for name in ("api.py", "studio_service.py"):
    (ok if (ROOT / name).is_file() else bad)(f"{name} present" if (ROOT / name).is_file() else f"{name} is missing")

# 2. the API itself
api = load("api")

if api is not None:
    source = Path(getattr(api, "__file__", "") or "")

    if source.name == "api.py" and hasattr(api, "app") and hasattr(api, "create_app"):
        ok(f"api.py loads and defines app (version {getattr(api, 'API_VERSION', '?')})")
    else:
        bad(f"'import api' loads {source} instead of api.py, so there is no app")

# 3. single-turn evaluation engine
needs(load("evaluation.engine", "run_evaluation"), "evaluation.engine.run_evaluation",
      ["dataframe", "metric_config_by_test", "metric_settings", "repetitions", "aggregation_method",
       "instability_threshold", "judge_provider", "judge_model", "progress_callback"])
catalog = load("evaluation.metrics.catalog", "METRIC_CATALOG")

if isinstance(catalog, dict) and catalog:
    sample = next(iter(catalog.values()))
    (ok if isinstance(sample, dict) and "threshold" in sample else bad)(f"METRIC_CATALOG has {len(catalog)} metrics with thresholds")

# 4. multi-turn engine
needs(load("core.unified_orchestrator", "run_unified_multiturn"), "core.unified_orchestrator.run_unified_multiturn",
      ["normalized_dataset", "dry_run", "save_results"])
needs(load("core.scenario_adapter", "normalize_scenario"), "core.scenario_adapter.normalize_scenario", [])
has_methods(load("core.multiturn_result_store", "MultiTurnResultStore"), "MultiTurnResultStore",
            ["save_unified_run", "load_unified_run"])
registry = load("evaluation.multi_turn.metric_registry", "MultiTurnMetricRegistry")

if registry is not None:
    try:
        metrics = registry().list_all_metrics(enabled_only=True)
        ids = [m.get("metric_id") for m in metrics if isinstance(m, dict)]
        (ok if ids else bad)(f"MultiTurnMetricRegistry lists {len(ids)} conversation metrics" if ids
                             else "MultiTurnMetricRegistry lists no conversation metrics with a metric_id")
    except Exception as error:  # noqa: BLE001
        bad(f"MultiTurnMetricRegistry().list_all_metrics(enabled_only=True) failed: {type(error).__name__}: {error}")

# 5. run storage
store = load("core.run_store")

if store is not None:
    for name in ("RunStore", "RUNS_DIR", "create_run_id", "discover_runs"):
        (ok if hasattr(store, name) else bad)(f"core.run_store.{name}" + ("" if hasattr(store, name) else " is missing"))

    has_methods(getattr(store, "RunStore", None), "RunStore",
                ["load_aggregated_results", "has_guardrail_results", "load_guardrail_results", "save_guardrail_results",
                 "has_redteam_results", "load_redteam_results", "save_redteam_results"])

    if hasattr(store, "RUNS_DIR"):
        ok(f"runs folder: {store.RUNS_DIR} ({'exists' if Path(store.RUNS_DIR).is_dir() else 'not created yet'})")

# 6. guardrails, red team, reports
has_methods(load("guardrails.profiles", "ProfileStore"), "guardrails.profiles.ProfileStore", ["load", "list_profiles"])
needs(load("guardrails.engine", "audit_policy"), "guardrails.engine.audit_policy", [])
needs(load("security.runner", "run_red_team"), "security.runner.run_red_team", [])
rt = load("security.catalog", "RED_TEAM_CATALOG")

if isinstance(rt, dict):
    ok(f"RED_TEAM_CATALOG has {len(rt)} categories")

has_methods(load("reports.unified_report"), "reports.unified_report",
            ["load_run_report_data", "generate_unified_html", "findings_table", "build_excel",
             "save_case_snapshot", "lookup_from_frame", "lookup_from_unified"])

print()

if problems:
    print(f"{len(problems)} problem(s). Fix them before starting the API.")
    sys.exit(1)

print("All good. Start the API with:  python api.py --port 8765 --token-file token.txt")
