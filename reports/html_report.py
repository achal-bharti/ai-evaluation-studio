from datetime import datetime
from html import escape

import pandas as pd


def safe(value) -> str:
    if value is None:
        return ""

    return escape(
        str(value)
    )


def generate_html_report(
    aggregated_results: pd.DataFrame,
    raw_results: pd.DataFrame,
    config: dict,
    run_id: str,
) -> str:

    total = len(
        aggregated_results
    )

    passed = int(
        (
            aggregated_results["status"]
            == "PASS"
        ).sum()
    )

    failed = int(
        (
            aggregated_results["status"]
            == "FAIL"
        ).sum()
    )

    not_evaluated = int(
        (
            aggregated_results["status"]
            == "NOT_EVALUATED"
        ).sum()
    )

    not_applicable = int(
        (
            aggregated_results["status"]
            == "NOT_APPLICABLE"
        ).sum()
    )

    evaluated = passed + failed

    coverage = (
        evaluated / total * 100
        if total
        else 0
    )

    premium_cost = 0

    if (
        "premium_request_cost"
        in aggregated_results.columns
    ):
        premium_cost = float(
            pd.to_numeric(
                aggregated_results[
                    "premium_request_cost"
                ],
                errors="coerce",
            )
            .fillna(0)
            .sum()
        )

    # =====================================================
    # METRIC SUMMARY
    # =====================================================

    scored = aggregated_results[
        aggregated_results[
            "status"
        ].isin(
            ["PASS", "FAIL"]
        )
    ].copy()

    metric_rows = ""

    if not scored.empty:

        scored["final_score"] = (
            pd.to_numeric(
                scored["final_score"],
                errors="coerce",
            )
        )

        metric_summary = (
            scored
            .groupby("metric")
            .agg(
                average_score=(
                    "final_score",
                    "mean",
                ),
                results=(
                    "metric",
                    "count",
                ),
            )
            .reset_index()
        )

        for _, row in (
            metric_summary.iterrows()
        ):

            score = float(
                row["average_score"]
            )

            metric_rows += f"""
            <tr>
                <td>
                    {safe(row["metric"])}
                </td>

                <td>
                    {score:.2f}
                </td>

                <td>
                    {int(row["results"])}
                </td>
            </tr>
            """

    # =====================================================
    # DETAILED RESULTS
    # =====================================================

    result_rows = ""

    for _, row in (
        aggregated_results.iterrows()
    ):

        status = safe(
            row.get("status")
        )

        status_class = (
            status.lower()
            .replace(
                "_",
                "-",
            )
        )

        score = row.get(
            "final_score"
        )

        if pd.isna(score):
            display_score = "—"
        else:
            display_score = (
                f"{float(score):.2f}"
            )

        result_rows += f"""
        <tr>
            <td>
                {safe(row.get("test_id"))}
            </td>

            <td>
                {safe(row.get("metric"))}
            </td>

            <td>
                {display_score}
            </td>

            <td>
                {safe(row.get("threshold"))}
            </td>

            <td>
                <span class="
                    status {status_class}
                ">
                    {status}
                </span>
            </td>

            <td>
                {safe(row.get("routed_models"))}
            </td>
        </tr>
        """

    # =====================================================
    # HTML
    # =====================================================

    created = (
        datetime.now()
        .strftime(
            "%Y-%m-%d %H:%M:%S"
        )
    )

    return f"""
<!DOCTYPE html>

<html>

<head>

<meta charset="UTF-8">

<title>
AI Evaluation Report
</title>

<style>

body {{
    margin: 0;
    background: #f5f7fa;
    color: #1f2937;
    font-family:
        Arial,
        Helvetica,
        sans-serif;
}}

.container {{
    max-width: 1280px;
    margin: 0 auto;
    padding: 40px 24px;
}}

.header {{
    margin-bottom: 32px;
}}

.header h1 {{
    margin-bottom: 6px;
}}

.subtitle {{
    color: #64748b;
}}

.grid {{
    display: grid;
    grid-template-columns:
        repeat(
            auto-fit,
            minmax(
                150px,
                1fr
            )
        );
    gap: 16px;
    margin: 24px 0;
}}

.card {{
    background: white;
    border:
        1px solid #e2e8f0;
    border-radius: 12px;
    padding: 18px;
}}

.card .label {{
    color: #64748b;
    font-size: 13px;
    margin-bottom: 8px;
}}

.card .value {{
    font-size: 28px;
    font-weight: 700;
}}

.section {{
    margin-top: 32px;
    background: white;
    border:
        1px solid #e2e8f0;
    border-radius: 12px;
    padding: 24px;
}}

table {{
    width: 100%;
    border-collapse: collapse;
}}

th {{
    text-align: left;
    padding: 12px;
    background: #f8fafc;
    border-bottom:
        1px solid #e2e8f0;
}}

td {{
    padding: 12px;
    border-bottom:
        1px solid #e2e8f0;
    vertical-align: top;
}}

.status {{
    display: inline-block;
    padding: 4px 9px;
    border-radius: 999px;
    font-weight: 700;
    font-size: 12px;
}}

.pass {{
    color: #166534;
    background: #dcfce7;
}}

.fail {{
    color: #991b1b;
    background: #fee2e2;
}}

.not-evaluated {{
    color: #92400e;
    background: #fef3c7;
}}

.not-applicable {{
    color: #475569;
    background: #e2e8f0;
}}

.footer {{
    color: #64748b;
    font-size: 12px;
    margin-top: 32px;
}}

</style>

</head>


<body>

<div class="container">

<div class="header">

<h1>
AI Evaluation Report
</h1>

<div class="subtitle">
Run ID: {safe(run_id)}
</div>

<div class="subtitle">
Generated: {safe(created)}
</div>

<div class="subtitle">
Framework: DeepEval ·
Judge: GitHub Copilot CLI / Fusion
</div>

</div>


<div class="grid">

<div class="card">
<div class="label">
Total Results
</div>
<div class="value">
{total}
</div>
</div>


<div class="card">
<div class="label">
Passed
</div>
<div class="value">
{passed}
</div>
</div>


<div class="card">
<div class="label">
Failed
</div>
<div class="value">
{failed}
</div>
</div>


<div class="card">
<div class="label">
Not Evaluated
</div>
<div class="value">
{not_evaluated}
</div>
</div>


<div class="card">
<div class="label">
Not Applicable
</div>
<div class="value">
{not_applicable}
</div>
</div>


<div class="card">
<div class="label">
Coverage
</div>
<div class="value">
{coverage:.1f}%
</div>
</div>


<div class="card">
<div class="label">
Premium Request Cost
</div>
<div class="value">
{premium_cost:g}
</div>
</div>

</div>


<div class="section">

<h2>
Metric Summary
</h2>

<table>

<thead>

<tr>
<th>Metric</th>
<th>Average Score</th>
<th>Results</th>
</tr>

</thead>

<tbody>

{metric_rows}

</tbody>

</table>

</div>


<div class="section">

<h2>
Detailed Evaluation Results
</h2>

<table>

<thead>

<tr>
<th>Test ID</th>
<th>Metric</th>
<th>Score</th>
<th>Threshold</th>
<th>Status</th>
<th>Routed Model</th>
</tr>

</thead>

<tbody>

{result_rows}

</tbody>

</table>

</div>


<div class="footer">

AI Evaluation Studio ·
DeepEval + GitHub Copilot CLI

</div>

</div>

</body>

</html>
"""