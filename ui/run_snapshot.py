"""Keep each run's prompts and conversations with the run.

Reports read this file later, so they show the exact prompts and chatbot
responses that were evaluated, even after another dataset is loaded.
Saving never stops or changes an evaluation run: any problem is ignored.
"""

from __future__ import annotations

from typing import Any

import pandas as pd


def snapshot_cases(run_id: str, cases: Any) -> bool:
    """Save the cases that were just evaluated.

    cases: a table of CSV-style cases (id, question, actual_output ...)
    or a list of Unified JSON test case dictionaries.
    Returns True when something was saved.
    """
    try:
        from reports.unified_report import (
            lookup_from_frame,
            lookup_from_unified,
            save_case_snapshot,
        )

        if isinstance(cases, pd.DataFrame):
            lookup = lookup_from_frame(cases)
        else:
            lookup = lookup_from_unified({"test_cases": list(cases or [])})

        if not run_id or not lookup:
            return False

        save_case_snapshot(str(run_id), lookup)
        return True

    except Exception:
        return False
