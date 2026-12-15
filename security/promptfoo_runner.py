"""Execute a generated Promptfoo configuration and normalize its findings.

Supports existing built-in and custom captured-response assertions. A failing
assertion is an evaluation result, not necessarily a subprocess failure.
"""
from __future__ import annotations

import json
import os
import subprocess
from datetime import datetime
from pathlib import Path
from uuid import uuid4

from security.promptfoo_normalizer import normalize_promptfoo_results

PROJECT_ROOT = Path(__file__).resolve().parent.parent
PROMPTFOO_DIR = PROJECT_ROOT / "promptfoo"
RESULTS_DIR = PROMPTFOO_DIR / "results"
RESULTS_DIR.mkdir(parents=True, exist_ok=True)


def run_promptfoo(config_path: Path, timeout_seconds: int = 300) -> dict:
    """Run Promptfoo and return normalized results with execution metadata.

    The generated YAML may include built-in and custom assertions. This runner
    is deliberately unaware of the assertion types: the normalizer interprets
    the results, keeping the UI and runner loosely coupled.
    """
    config_path = Path(config_path).resolve()
    if not config_path.is_file():
        raise FileNotFoundError(f"Promptfoo configuration was not found: {config_path}")
    if timeout_seconds <= 0:
        raise ValueError("timeout_seconds must be positive.")

    # Unique filenames prevent consecutive runs from overwriting one another.
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    output_file = RESULTS_DIR / f"promptfoo_{timestamp}_{uuid4().hex[:8]}.json"

    command = [
        "npx.cmd" if os.name == "nt" else "npx",
        "promptfoo@latest",
        "eval",
        "-c",
        str(config_path),
        "--output",
        str(output_file),
    ]

    try:
        process = subprocess.run(
            command,
            cwd=str(PROMPTFOO_DIR),
            capture_output=True,
            text=True,
            timeout=timeout_seconds,
            encoding="utf-8",
            errors="replace",
            check=False,
        )
    except FileNotFoundError as exc:
        raise RuntimeError(
            "Node.js/npx was not found. Install Node.js and verify 'npx --version'."
        ) from exc
    except subprocess.TimeoutExpired as exc:
        raise RuntimeError(f"Promptfoo execution timed out after {timeout_seconds} seconds.") from exc

    # Promptfoo may return nonzero when assertions fail. Preserve that as a
    # completed evaluation if a valid results artifact exists.
    if not output_file.is_file() or output_file.stat().st_size == 0:
        message = process.stderr.strip() or process.stdout.strip() or (
            "Promptfoo did not create the expected JSON output."
        )
        raise RuntimeError(message[:1200])

    try:
        with output_file.open("r", encoding="utf-8") as handle:
            data = json.load(handle)
    except (json.JSONDecodeError, UnicodeDecodeError) as exc:
        raise RuntimeError("Promptfoo created an output file, but it was not valid JSON.") from exc

    if not isinstance(data, dict):
        raise RuntimeError("Promptfoo JSON output must be an object.")

    normalized_results = normalize_promptfoo_results(data)
    return {
        "eval_id": data.get("evalId", ""),
        "data": data,
        "results": normalized_results,
        "stdout": process.stdout,
        "stderr": process.stderr,
        "returncode": process.returncode,
        "config_path": str(config_path),
        "output_file": str(output_file),
    }
