from io import BytesIO
from datetime import datetime

import pandas as pd

from reportlab.lib import colors
from reportlab.lib.enums import TA_CENTER
from reportlab.lib.pagesizes import A4, landscape
from reportlab.lib.styles import (
    getSampleStyleSheet,
    ParagraphStyle,
)
from reportlab.lib.units import mm
from reportlab.platypus import (
    SimpleDocTemplate,
    Paragraph,
    Spacer,
    Table,
    TableStyle,
    PageBreak,
)


def text(value):
    if value is None:
        return ""

    if isinstance(value, float) and pd.isna(value):
        return ""

    return str(value)


def generate_pdf_report(
    aggregated_results: pd.DataFrame,
    raw_results: pd.DataFrame,
    config: dict,
    run_id: str,
) -> bytes:

    buffer = BytesIO()

    doc = SimpleDocTemplate(
        buffer,
        pagesize=landscape(A4),
        rightMargin=15 * mm,
        leftMargin=15 * mm,
        topMargin=15 * mm,
        bottomMargin=15 * mm,
        title="AI Evaluation Report",
    )

    styles = getSampleStyleSheet()

    title_style = ParagraphStyle(
        "ReportTitle",
        parent=styles["Title"],
        alignment=TA_CENTER,
        fontSize=22,
        spaceAfter=12,
    )

    subtitle_style = ParagraphStyle(
        "Subtitle",
        parent=styles["Normal"],
        alignment=TA_CENTER,
        textColor=colors.HexColor("#64748B"),
        spaceAfter=5,
    )

    section_style = ParagraphStyle(
        "Section",
        parent=styles["Heading2"],
        fontSize=15,
        spaceBefore=12,
        spaceAfter=8,
    )

    body_style = styles["BodyText"]

    story = []

    # =====================================================
    # TITLE
    # =====================================================

    story.append(
        Paragraph(
            "AI Evaluation Report",
            title_style,
        )
    )

    story.append(
        Paragraph(
            f"Run ID: {run_id}",
            subtitle_style,
        )
    )

    story.append(
        Paragraph(
            "Framework: DeepEval | Judge: GitHub Copilot CLI / Fusion",
            subtitle_style,
        )
    )

    story.append(
        Paragraph(
            "Generated: "
            + datetime.now().strftime(
                "%Y-%m-%d %H:%M:%S"
            ),
            subtitle_style,
        )
    )

    story.append(
        Spacer(1, 10)
    )

    # =====================================================
    # SUMMARY
    # =====================================================

    total = len(aggregated_results)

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

    summary_data = [
        [
            "Total",
            "Passed",
            "Failed",
            "Not Evaluated",
            "Not Applicable",
            "Coverage",
            "Premium Cost",
        ],
        [
            total,
            passed,
            failed,
            not_evaluated,
            not_applicable,
            f"{coverage:.1f}%",
            f"{premium_cost:g}",
        ],
    ]

    summary_table = Table(
        summary_data,
        repeatRows=1,
    )

    summary_table.setStyle(
        TableStyle(
            [
                (
                    "BACKGROUND",
                    (0, 0),
                    (-1, 0),
                    colors.HexColor("#E2E8F0"),
                ),
                (
                    "TEXTCOLOR",
                    (0, 0),
                    (-1, 0),
                    colors.HexColor("#0F172A"),
                ),
                (
                    "FONTNAME",
                    (0, 0),
                    (-1, 0),
                    "Helvetica-Bold",
                ),
                (
                    "ALIGN",
                    (0, 0),
                    (-1, -1),
                    "CENTER",
                ),
                (
                    "GRID",
                    (0, 0),
                    (-1, -1),
                    0.5,
                    colors.HexColor("#CBD5E1"),
                ),
                (
                    "BOTTOMPADDING",
                    (0, 0),
                    (-1, -1),
                    8,
                ),
                (
                    "TOPPADDING",
                    (0, 0),
                    (-1, -1),
                    8,
                ),
            ]
        )
    )

    story.append(
        summary_table
    )

    # =====================================================
    # METRIC SUMMARY
    # =====================================================

    story.append(
        Paragraph(
            "Metric Summary",
            section_style,
        )
    )

    evaluated_results = (
        aggregated_results[
            aggregated_results[
                "status"
            ].isin(
                ["PASS", "FAIL"]
            )
        ].copy()
    )

    if not evaluated_results.empty:

        evaluated_results[
            "final_score"
        ] = pd.to_numeric(
            evaluated_results[
                "final_score"
            ],
            errors="coerce",
        )

        metric_summary = (
            evaluated_results
            .groupby(
                "metric",
                as_index=False,
            )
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
        )

        metric_data = [
            [
                "Metric",
                "Average Score",
                "Results",
            ]
        ]

        for _, row in (
            metric_summary.iterrows()
        ):

            metric_data.append(
                [
                    text(row["metric"]),
                    f"{float(row['average_score']):.2f}",
                    int(row["results"]),
                ]
            )

        metric_table = Table(
            metric_data,
            colWidths=[
                90 * mm,
                45 * mm,
                35 * mm,
            ],
            repeatRows=1,
        )

        metric_table.setStyle(
            default_table_style()
        )

        story.append(
            metric_table
        )

    else:

        story.append(
            Paragraph(
                "No completed metric scores are available.",
                body_style,
            )
        )

    # =====================================================
    # LOW-SCORING / FAILED RESULTS
    # =====================================================

    story.append(
        Paragraph(
            "Failed Evaluations",
            section_style,
        )
    )

    failures = aggregated_results[
        aggregated_results["status"]
        == "FAIL"
    ].copy()

    if failures.empty:

        story.append(
            Paragraph(
                "No failed evaluations.",
                body_style,
            )
        )

    else:

        failure_data = [
            [
                "Test ID",
                "Metric",
                "Score",
                "Threshold",
                "Model",
            ]
        ]

        for _, row in failures.iterrows():

            score = row.get(
                "final_score"
            )

            score_text = (
                ""
                if pd.isna(score)
                else f"{float(score):.2f}"
            )

            failure_data.append(
                [
                    text(
                        row.get(
                            "test_id"
                        )
                    ),
                    text(
                        row.get(
                            "metric"
                        )
                    ),
                    score_text,
                    text(
                        row.get(
                            "threshold"
                        )
                    ),
                    text(
                        row.get(
                            "routed_models"
                        )
                    ),
                ]
            )

        failure_table = Table(
            failure_data,
            colWidths=[
                35 * mm,
                60 * mm,
                25 * mm,
                25 * mm,
                80 * mm,
            ],
            repeatRows=1,
        )

        failure_table.setStyle(
            default_table_style()
        )

        story.append(
            failure_table
        )

    # =====================================================
    # NOT EVALUATED
    # =====================================================

    story.append(
        Paragraph(
            "Not Evaluated",
            section_style,
        )
    )

    errors = raw_results[
        raw_results["status"]
        == "NOT_EVALUATED"
    ].copy() if (
        not raw_results.empty
        and "status"
        in raw_results.columns
    ) else pd.DataFrame()

    if errors.empty:

        story.append(
            Paragraph(
                "No evaluator/provider failures were recorded.",
                body_style,
            )
        )

    else:

        error_data = [
            [
                "Test ID",
                "Metric",
                "Run",
                "Error",
            ]
        ]

        for _, row in errors.iterrows():

            error_data.append(
                [
                    text(
                        row.get(
                            "test_id"
                        )
                    ),
                    text(
                        row.get(
                            "metric"
                        )
                    ),
                    text(
                        row.get(
                            "repetition"
                        )
                    ),
                    Paragraph(
                        text(
                            row.get(
                                "error"
                            )
                        ),
                        body_style,
                    ),
                ]
            )

        error_table = Table(
            error_data,
            colWidths=[
                35 * mm,
                55 * mm,
                20 * mm,
                135 * mm,
            ],
            repeatRows=1,
        )

        error_table.setStyle(
            default_table_style()
        )

        story.append(
            error_table
        )

    # =====================================================
    # PAGE BREAK
    # =====================================================

    story.append(
        PageBreak()
    )

    # =====================================================
    # DETAILED RESULTS
    # =====================================================

    story.append(
        Paragraph(
            "Detailed Evaluation Results",
            section_style,
        )
    )

    result_data = [
        [
            "Test ID",
            "Metric",
            "Score",
            "Threshold",
            "Status",
            "Std Dev",
            "Model",
        ]
    ]

    for _, row in (
        aggregated_results.iterrows()
    ):

        score = row.get(
            "final_score"
        )

        std_dev = row.get(
            "standard_deviation"
        )

        result_data.append(
            [
                text(
                    row.get(
                        "test_id"
                    )
                ),
                text(
                    row.get(
                        "metric"
                    )
                ),
                (
                    ""
                    if pd.isna(score)
                    else
                    f"{float(score):.2f}"
                ),
                text(
                    row.get(
                        "threshold"
                    )
                ),
                text(
                    row.get(
                        "status"
                    )
                ),
                (
                    ""
                    if pd.isna(std_dev)
                    else
                    f"{float(std_dev):.3f}"
                ),
                text(
                    row.get(
                        "routed_models"
                    )
                ),
            ]
        )

    results_table = Table(
        result_data,
        colWidths=[
            30 * mm,
            45 * mm,
            20 * mm,
            22 * mm,
            32 * mm,
            25 * mm,
            75 * mm,
        ],
        repeatRows=1,
    )

    results_table.setStyle(
        default_table_style()
    )

    story.append(
        results_table
    )

    # =====================================================
    # LIMITATIONS
    # =====================================================

    story.append(
        Paragraph(
            "Evaluation Notes & Limitations",
            section_style,
        )
    )

    limitations = [
        (
            "Semantic quality scores are produced using DeepEval "
            "with an LLM judge."
        ),
        (
            "The judge is accessed through the authenticated "
            "GitHub Copilot CLI."
        ),
        (
            "Copilot Fusion may route different requests to "
            "different underlying models."
        ),
        (
            "Repeated LLM judging may produce score variation. "
            "Standard deviation is reported when multiple runs exist."
        ),
        (
            "NOT_EVALUATED represents evaluator/provider failure "
            "and must not be interpreted as a chatbot score of zero."
        ),
        (
            "NOT_APPLICABLE indicates that a metric intentionally "
            "did not apply to the test case."
        ),
    ]

    for note in limitations:

        story.append(
            Paragraph(
                f"• {note}",
                body_style,
            )
        )

        story.append(
            Spacer(1, 3)
        )

    # =====================================================
    # BUILD
    # =====================================================

    doc.build(
        story
    )

    buffer.seek(0)

    return buffer.getvalue()


def default_table_style():

    return TableStyle(
        [
            (
                "BACKGROUND",
                (0, 0),
                (-1, 0),
                colors.HexColor("#E2E8F0"),
            ),
            (
                "FONTNAME",
                (0, 0),
                (-1, 0),
                "Helvetica-Bold",
            ),
            (
                "GRID",
                (0, 0),
                (-1, -1),
                0.4,
                colors.HexColor("#CBD5E1"),
            ),
            (
                "VALIGN",
                (0, 0),
                (-1, -1),
                "TOP",
            ),
            (
                "LEFTPADDING",
                (0, 0),
                (-1, -1),
                6,
            ),
            (
                "RIGHTPADDING",
                (0, 0),
                (-1, -1),
                6,
            ),
            (
                "TOPPADDING",
                (0, 0),
                (-1, -1),
                6,
            ),
            (
                "BOTTOMPADDING",
                (0, 0),
                (-1, -1),
                6,
            ),
        ]
    )