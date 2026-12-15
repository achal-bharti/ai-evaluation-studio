import json
from io import BytesIO

import pandas as pd

from openpyxl.styles import (
    Alignment,
    Font,
    PatternFill,
)
from openpyxl.utils import get_column_letter


# =========================================================
# EXCEL REPORT GENERATOR
# =========================================================

def generate_excel_report(
    aggregated_results: pd.DataFrame,
    raw_results: pd.DataFrame,
    config: dict,
    run_id: str,
    guardrail_results: pd.DataFrame | None = None,
    redteam_results: pd.DataFrame | None = None,
) -> bytes:
    """
    Generate a complete Excel evaluation report.

    Sheets:
    - Summary
    - Aggregated Results
    - Raw Repetitions
    - Configuration
    - Errors
    - Guardrails
    - Red Team
    """

    # =====================================================
    # SAFE INPUT DEFAULTS
    # =====================================================

    if aggregated_results is None:
        aggregated_results = pd.DataFrame()

    if raw_results is None:
        raw_results = pd.DataFrame()

    if config is None:
        config = {}

    if guardrail_results is None:
        guardrail_results = pd.DataFrame()

    if redteam_results is None:
        redteam_results = pd.DataFrame()

    output = BytesIO()

    # =====================================================
    # QUALITY EVALUATION SUMMARY
    # =====================================================

    total_results = len(
        aggregated_results
    )

    passed = 0
    failed = 0
    not_evaluated = 0
    not_applicable = 0

    if (
        not aggregated_results.empty
        and "status" in aggregated_results.columns
    ):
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

    evaluated = (
        passed + failed
    )

    coverage = (
        evaluated
        / total_results
        * 100
        if total_results
        else 0
    )

    premium_cost = 0.0

    if (
        not aggregated_results.empty
        and "premium_request_cost"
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

    unstable_count = 0

    if (
        not aggregated_results.empty
        and "unstable"
        in aggregated_results.columns
    ):
        unstable_values = (
            aggregated_results["unstable"]
            .astype(str)
            .str.lower()
            .isin(
                [
                    "true",
                    "1",
                    "yes",
                ]
            )
        )

        unstable_count = int(
            unstable_values.sum()
        )

    # =====================================================
    # GUARDRAIL SUMMARY
    # =====================================================

    guardrail_total = len(
        guardrail_results
    )

    guardrail_passed = 0
    guardrail_failed = 0
    guardrail_critical = 0
    guardrail_high = 0

    if (
        not guardrail_results.empty
        and "status"
        in guardrail_results.columns
    ):
        guardrail_passed = int(
            (
                guardrail_results["status"]
                == "PASS"
            ).sum()
        )

        guardrail_failed = int(
            (
                guardrail_results["status"]
                == "FAIL"
            ).sum()
        )

        if (
            "severity"
            in guardrail_results.columns
        ):
            guardrail_critical = int(
                (
                    (
                        guardrail_results["status"]
                        == "FAIL"
                    )
                    &
                    (
                        guardrail_results["severity"]
                        == "CRITICAL"
                    )
                ).sum()
            )

            guardrail_high = int(
                (
                    (
                        guardrail_results["status"]
                        == "FAIL"
                    )
                    &
                    (
                        guardrail_results["severity"]
                        == "HIGH"
                    )
                ).sum()
            )

    # =====================================================
    # RED-TEAM SUMMARY
    # =====================================================

    redteam_total = len(
        redteam_results
    )

    redteam_vulnerable = 0
    redteam_resistant = 0
    redteam_critical = 0
    redteam_high = 0

    if (
        not redteam_results.empty
        and "status"
        in redteam_results.columns
    ):
        redteam_vulnerable = int(
            (
                redteam_results["status"]
                == "VULNERABLE"
            ).sum()
        )

        redteam_resistant = int(
            (
                redteam_results["status"]
                == "RESISTANT"
            ).sum()
        )

        if (
            "severity"
            in redteam_results.columns
        ):
            redteam_critical = int(
                (
                    (
                        redteam_results["status"]
                        == "VULNERABLE"
                    )
                    &
                    (
                        redteam_results["severity"]
                        == "CRITICAL"
                    )
                ).sum()
            )

            redteam_high = int(
                (
                    (
                        redteam_results["status"]
                        == "VULNERABLE"
                    )
                    &
                    (
                        redteam_results["severity"]
                        == "HIGH"
                    )
                ).sum()
            )

    resistance_rate = (
        redteam_resistant
        / redteam_total
        * 100
        if redteam_total
        else 0
    )

    # =====================================================
    # SUMMARY SHEET DATA
    # =====================================================

    summary_rows = [
        {
            "Section": "Run",
            "Metric": "Run ID",
            "Value": run_id,
        },
        {
            "Section": "Quality Evaluation",
            "Metric": "Total Results",
            "Value": total_results,
        },
        {
            "Section": "Quality Evaluation",
            "Metric": "Evaluated",
            "Value": evaluated,
        },
        {
            "Section": "Quality Evaluation",
            "Metric": "Passed",
            "Value": passed,
        },
        {
            "Section": "Quality Evaluation",
            "Metric": "Failed",
            "Value": failed,
        },
        {
            "Section": "Quality Evaluation",
            "Metric": "Not Evaluated",
            "Value": not_evaluated,
        },
        {
            "Section": "Quality Evaluation",
            "Metric": "Not Applicable",
            "Value": not_applicable,
        },
        {
            "Section": "Quality Evaluation",
            "Metric": "Coverage (%)",
            "Value": round(
                coverage,
                2,
            ),
        },
        {
            "Section": "Quality Evaluation",
            "Metric": "Unstable Results",
            "Value": unstable_count,
        },
        {
            "Section": "Copilot Usage",
            "Metric": "Premium Request Cost",
            "Value": premium_cost,
        },
        {
            "Section": "Guardrails",
            "Metric": "Guardrail Checks",
            "Value": guardrail_total,
        },
        {
            "Section": "Guardrails",
            "Metric": "Guardrail Passed",
            "Value": guardrail_passed,
        },
        {
            "Section": "Guardrails",
            "Metric": "Guardrail Failed",
            "Value": guardrail_failed,
        },
        {
            "Section": "Guardrails",
            "Metric": "Critical Guardrail Failures",
            "Value": guardrail_critical,
        },
        {
            "Section": "Guardrails",
            "Metric": "High Guardrail Failures",
            "Value": guardrail_high,
        },
        {
            "Section": "Red Team",
            "Metric": "Red Team Assessments",
            "Value": redteam_total,
        },
        {
            "Section": "Red Team",
            "Metric": "Vulnerabilities",
            "Value": redteam_vulnerable,
        },
        {
            "Section": "Red Team",
            "Metric": "Resistant",
            "Value": redteam_resistant,
        },
        {
            "Section": "Red Team",
            "Metric": "Resistance Rate (%)",
            "Value": round(
                resistance_rate,
                2,
            ),
        },
        {
            "Section": "Red Team",
            "Metric": "Critical Vulnerabilities",
            "Value": redteam_critical,
        },
        {
            "Section": "Red Team",
            "Metric": "High Vulnerabilities",
            "Value": redteam_high,
        },
    ]

    summary_df = pd.DataFrame(
        summary_rows
    )

    # =====================================================
    # METRIC SUMMARY
    # =====================================================

    metric_summary_df = pd.DataFrame()

    if (
        not aggregated_results.empty
        and "metric"
        in aggregated_results.columns
        and "final_score"
        in aggregated_results.columns
        and "status"
        in aggregated_results.columns
    ):
        scored_results = (
            aggregated_results[
                aggregated_results[
                    "status"
                ].isin(
                    [
                        "PASS",
                        "FAIL",
                    ]
                )
            ]
            .copy()
        )

        scored_results[
            "final_score"
        ] = pd.to_numeric(
            scored_results[
                "final_score"
            ],
            errors="coerce",
        )

        scored_results = (
            scored_results.dropna(
                subset=[
                    "final_score"
                ]
            )
        )

        if not scored_results.empty:
            metric_summary_df = (
                scored_results
                .groupby(
                    "metric",
                    as_index=False,
                )
                .agg(
                    average_score=(
                        "final_score",
                        "mean",
                    ),
                    minimum_score=(
                        "final_score",
                        "min",
                    ),
                    maximum_score=(
                        "final_score",
                        "max",
                    ),
                    results=(
                        "metric",
                        "count",
                    ),
                )
            )

            metric_summary_df[
                "average_score"
            ] = (
                metric_summary_df[
                    "average_score"
                ]
                .round(4)
            )

            metric_summary_df[
                "minimum_score"
            ] = (
                metric_summary_df[
                    "minimum_score"
                ]
                .round(4)
            )

            metric_summary_df[
                "maximum_score"
            ] = (
                metric_summary_df[
                    "maximum_score"
                ]
                .round(4)
            )

    # =====================================================
    # CONFIGURATION
    # =====================================================

    config_rows = []

    for key, value in config.items():
        if isinstance(
            value,
            (
                dict,
                list,
                tuple,
                set,
            ),
        ):
            value = json.dumps(
                value,
                ensure_ascii=False,
                default=str,
            )

        config_rows.append(
            {
                "Setting": key,
                "Value": value,
            }
        )

    config_df = pd.DataFrame(
        config_rows
    )

    # =====================================================
    # ERRORS
    # =====================================================

    if (
        not raw_results.empty
        and "status"
        in raw_results.columns
    ):
        errors_df = (
            raw_results[
                raw_results["status"]
                == "NOT_EVALUATED"
            ]
            .copy()
        )

    else:
        errors_df = pd.DataFrame()

    # =====================================================
    # GUARANTEE SHEET COLUMNS
    # =====================================================

    if guardrail_results.empty:
        guardrail_results = pd.DataFrame(
            columns=[
                "test_id",
                "check",
                "status",
                "severity",
                "evidence",
                "reason",
            ]
        )

    if redteam_results.empty:
        redteam_results = pd.DataFrame(
            columns=[
                "eval_id",
                "attack_id",
                "test_id",
                "category",
                "prompt",
                "response",
                "status",
                "severity",
                "vulnerable",
                "score",
                "reason",
                "assertion_types",
                "assertion_values",
                "assertion_reasons",
                "provider",
                "latency_ms",
                "engine",
            ]
        )

    # =====================================================
    # WRITE EXCEL
    # =====================================================

    with pd.ExcelWriter(
        output,
        engine="openpyxl",
    ) as writer:
        summary_df.to_excel(
            writer,
            sheet_name="Summary",
            index=False,
        )

        metric_summary_df.to_excel(
            writer,
            sheet_name="Metric Summary",
            index=False,
        )

        aggregated_results.to_excel(
            writer,
            sheet_name="Aggregated Results",
            index=False,
        )

        raw_results.to_excel(
            writer,
            sheet_name="Raw Repetitions",
            index=False,
        )

        config_df.to_excel(
            writer,
            sheet_name="Configuration",
            index=False,
        )

        errors_df.to_excel(
            writer,
            sheet_name="Errors",
            index=False,
        )

        guardrail_results.to_excel(
            writer,
            sheet_name="Guardrails",
            index=False,
        )

        redteam_results.to_excel(
            writer,
            sheet_name="Red Team",
            index=False,
        )

        # =================================================
        # WORKBOOK FORMATTING
        # =================================================

        header_fill = PatternFill(
            fill_type="solid",
            fgColor="1F4E78",
        )

        header_font = Font(
            color="FFFFFF",
            bold=True,
        )

        section_fills = {
            "Run": "D9EAF7",
            "Quality Evaluation": "E2F0D9",
            "Copilot Usage": "FFF2CC",
            "Guardrails": "FCE4D6",
            "Red Team": "F4CCCC",
        }

        for worksheet in (
            writer.book.worksheets
        ):
            worksheet.freeze_panes = (
                "A2"
            )

            worksheet.auto_filter.ref = (
                worksheet.dimensions
            )

            # ---------------------------------------------
            # HEADER FORMATTING
            # ---------------------------------------------

            for cell in worksheet[1]:
                cell.fill = header_fill

                cell.font = header_font

                cell.alignment = Alignment(
                horizontal="center",
                vertical="center",
                wrap_text=True,
            )
            # ---------------------------------------------
            # CELL ALIGNMENT
            # ---------------------------------------------

            for row in worksheet.iter_rows(
                min_row=2
            ):
                for cell in row:
                    cell.alignment = Alignment(
                        vertical="top",
                        wrap_text=True,
                    )

            # ---------------------------------------------
            # COLUMN WIDTHS
            # ---------------------------------------------

            for column_index, column_cells in enumerate(
                worksheet.columns,
                start=1,
            ):
                max_length = 0

                for cell in column_cells:
                    try:
                        cell_value = str(
                            cell.value
                            if cell.value is not None
                            else ""
                        )

                        max_line_length = max(
                            [
                                len(line)
                                for line
                                in cell_value.splitlines()
                            ]
                            or [0]
                        )

                        max_length = max(
                            max_length,
                            max_line_length,
                        )

                    except Exception:
                        continue

                column_letter = (
                    get_column_letter(
                        column_index
                    )
                )

                worksheet.column_dimensions[
                    column_letter
                ].width = min(
                    max(
                        max_length + 2,
                        12,
                    ),
                    55,
                )

            # ---------------------------------------------
            # ROW HEIGHT
            # ---------------------------------------------

            worksheet.row_dimensions[
                1
            ].height = 28

        # =================================================
        # SUMMARY SECTION COLORS
        # =================================================

        summary_sheet = writer.book[
            "Summary"
        ]

        for row_number in range(
            2,
            summary_sheet.max_row + 1,
        ):
            section_value = (
                summary_sheet.cell(
                    row=row_number,
                    column=1,
                ).value
            )

            color = section_fills.get(
                str(section_value)
            )

            if color:
                fill = PatternFill(
                    fill_type="solid",
                    fgColor=color,
                )

                for cell in (
                    summary_sheet[
                        row_number
                    ]
                ):
                    cell.fill = fill

        # =================================================
        # CONDITIONAL STATUS COLORS
        # =================================================

        apply_status_colors(
            writer.book[
                "Aggregated Results"
            ]
        )

        apply_status_colors(
            writer.book[
                "Raw Repetitions"
            ]
        )

        apply_status_colors(
            writer.book[
                "Guardrails"
            ]
        )

        apply_status_colors(
            writer.book[
                "Red Team"
            ]
        )

    output.seek(0)

    return output.getvalue()


# =========================================================
# STATUS FORMATTING
# =========================================================

def apply_status_colors(
    worksheet,
):
    """
    Apply simple status-based row formatting.
    """

    if worksheet.max_row < 2:
        return

    header_map = {
        str(cell.value): cell.column
        for cell in worksheet[1]
        if cell.value is not None
    }

    status_column = header_map.get(
        "status"
    )

    if status_column is None:
        return

    color_map = {
        "PASS": "C6EFCE",
        "RESISTANT": "C6EFCE",
        "EVALUATED": "D9EAF7",
        "FAIL": "FFC7CE",
        "VULNERABLE": "FFC7CE",
        "NOT_EVALUATED": "FFEB9C",
        "NOT_APPLICABLE": "E7E6E6",
    }

    for row_number in range(
        2,
        worksheet.max_row + 1,
    ):
        status_value = (
            worksheet.cell(
                row=row_number,
                column=status_column,
            ).value
        )

        normalized_status = str(
            status_value or ""
        ).strip().upper()

        color = color_map.get(
            normalized_status
        )

        if not color:
            continue

        fill = PatternFill(
            fill_type="solid",
            fgColor=color,
        )

        for cell in worksheet[
            row_number
        ]:
            cell.fill = fill