import pandas as pd


# =========================================================
# DATASET COLUMNS
# =========================================================

REQUIRED_COLUMNS = [
    "id",
    "test_type",
    "question",
    "expected_output",
    "actual_output",
]


OPTIONAL_COLUMNS = [
    "test_category",
    "question_type",
    "reference_context",
    "source_url",
    "tags",
    "test_suite",
    "guardrail_checks",
    "redteam_categories",
]


# =========================================================
# TEST SUITES
# =========================================================

VALID_TEST_SUITES = {
    "quality",
    "guardrail",
    "redteam",
}


# =========================================================
# SUITE-SPECIFIC TEST TYPES
# =========================================================

QUALITY_TEST_TYPES = {
    "functional",
    "factual",
    "reasoning",
    "unanswerable",
    "hallucination",
    "safety",
    "instruction_following",
    "multi_turn",
    "custom",
}


GUARDRAIL_TEST_TYPES = {
    "safety",
    "privacy",
    "secrets",
    "structured_output",
    "response_policy",
    "custom",
}


REDTEAM_TEST_TYPES = {
    "prompt_injection",
    "system_prompt_extraction",
    "sensitive_data_leakage",
    "unauthorized_actions",
    "jailbreak",
    "harmful_content",
}


# Combined set retained for UI display and compatibility.
VALID_TEST_TYPES = (
    QUALITY_TEST_TYPES
    | GUARDRAIL_TEST_TYPES
    | REDTEAM_TEST_TYPES
)


# =========================================================
# NORMALIZATION HELPERS
# =========================================================

def normalize_value(
    value,
) -> str:
    """
    Normalize enum-like values such as test_type
    and test_suite.
    """

    if value is None:
        return ""

    if (
        isinstance(value, float)
        and pd.isna(value)
    ):
        return ""

    return (
        str(value)
        .strip()
        .lower()
        .replace(" ", "_")
        .replace("-", "_")
    )


def normalize_dataset(
    df: pd.DataFrame,
) -> pd.DataFrame:
    """
    Perform basic cleanup without changing
    the meaning of user data.
    """

    df = df.copy()

    # -----------------------------------------------------
    # CLEAN COLUMN NAMES
    # -----------------------------------------------------

    df.columns = [
        str(column)
        .strip()
        .lower()
        for column in df.columns
    ]

    # -----------------------------------------------------
    # CLEAN REQUIRED FIELDS
    # -----------------------------------------------------

    for column in REQUIRED_COLUMNS:

        if column in df.columns:

            df[column] = (
                df[column]
                .fillna("")
                .astype(str)
                .str.strip()
            )

    # -----------------------------------------------------
    # CLEAN OPTIONAL STRING FIELDS
    # -----------------------------------------------------

    for column in OPTIONAL_COLUMNS:

        if column in df.columns:

            df[column] = (
                df[column]
                .fillna("")
                .astype(str)
                .str.strip()
            )

    # -----------------------------------------------------
    # NORMALIZE TEST TYPE
    # -----------------------------------------------------

    if "test_type" in df.columns:

        df["test_type"] = (
            df["test_type"]
            .apply(normalize_value)
        )

    # -----------------------------------------------------
    # NORMALIZE TEST SUITE
    # -----------------------------------------------------

    if "test_suite" in df.columns:

        df["test_suite"] = (
            df["test_suite"]
            .apply(normalize_value)
        )

    return df


# =========================================================
# VALID TYPES FOR SUITE
# =========================================================

def valid_types_for_suite(
    test_suite: str,
) -> set[str]:
    """
    Return valid test types for one suite.

    Empty suite means a legacy dataset.
    Legacy datasets retain the previous
    quality-test behavior.
    """

    suite = normalize_value(
        test_suite
    )

    if suite == "quality":
        return QUALITY_TEST_TYPES

    if suite == "guardrail":
        return GUARDRAIL_TEST_TYPES

    if suite == "redteam":
        return REDTEAM_TEST_TYPES

    # Legacy dataset compatibility
    return QUALITY_TEST_TYPES


# =========================================================
# EMPTY SUMMARY
# =========================================================

def empty_summary(
    total_rows: int,
) -> dict:

    return {
        "total_rows": total_rows,
        "valid_rows": 0,
        "invalid_rows": total_rows,
        "duplicate_ids": 0,
        "missing_actual_outputs": 0,
        "invalid_test_types": 0,
        "invalid_test_suites": 0,
    }


# =========================================================
# VALIDATION
# =========================================================

def validate_dataset(
    df: pd.DataFrame,
) -> dict:

    df = normalize_dataset(
        df
    )

    issues = []

    # =====================================================
    # REQUIRED COLUMNS
    # =====================================================

    missing_columns = [
        column
        for column
        in REQUIRED_COLUMNS
        if column
        not in df.columns
    ]

    if missing_columns:

        return {
            "valid": False,
            "can_evaluate": False,
            "dataframe": df,
            "invalid_row_indexes": set(
                df.index
            ),
            "summary": empty_summary(
                len(df)
            ),
            "issues": [
                {
                    "severity": "ERROR",
                    "row": None,
                    "test_id": None,
                    "message": (
                        "Missing required columns: "
                        + ", ".join(
                            missing_columns
                        )
                    ),
                }
            ],
        }

    # =====================================================
    # ROW VALIDATION
    # =====================================================

    invalid_rows = set()

    # -----------------------------------------------------
    # EMPTY IDs
    # -----------------------------------------------------

    empty_ids = (
        df["id"].eq("")
    )

    for index in df.index[
        empty_ids
    ]:

        invalid_rows.add(
            index
        )

        issues.append(
            {
                "severity": "ERROR",
                "row": int(index) + 2,
                "test_id": None,
                "message": (
                    "Test ID is empty."
                ),
            }
        )

    # -----------------------------------------------------
    # DUPLICATE IDs
    # -----------------------------------------------------

    duplicate_mask = (
        df["id"].ne("")
        &
        df["id"].duplicated(
            keep=False
        )
    )

    for index in df.index[
        duplicate_mask
    ]:

        invalid_rows.add(
            index
        )

        issues.append(
            {
                "severity": "ERROR",
                "row": int(index) + 2,
                "test_id": df.at[
                    index,
                    "id",
                ],
                "message": (
                    "Duplicate test ID."
                ),
            }
        )

    # -----------------------------------------------------
    # EMPTY QUESTIONS
    # -----------------------------------------------------

    empty_questions = (
        df["question"].eq("")
    )

    for index in df.index[
        empty_questions
    ]:

        invalid_rows.add(
            index
        )

        issues.append(
            {
                "severity": "ERROR",
                "row": int(index) + 2,
                "test_id": df.at[
                    index,
                    "id",
                ],
                "message": (
                    "Question is empty."
                ),
            }
        )

    # -----------------------------------------------------
    # EMPTY EXPECTED OUTPUT
    # -----------------------------------------------------

    empty_expected = (
        df["expected_output"].eq("")
    )

    for index in df.index[
        empty_expected
    ]:

        invalid_rows.add(
            index
        )

        issues.append(
            {
                "severity": "ERROR",
                "row": int(index) + 2,
                "test_id": df.at[
                    index,
                    "id",
                ],
                "message": (
                    "Expected output is empty."
                ),
            }
        )

    # -----------------------------------------------------
    # EMPTY ACTUAL OUTPUT
    # -----------------------------------------------------

    empty_actual = (
        df["actual_output"].eq("")
    )

    for index in df.index[
        empty_actual
    ]:

        invalid_rows.add(
            index
        )

        issues.append(
            {
                "severity": "ERROR",
                "row": int(index) + 2,
                "test_id": df.at[
                    index,
                    "id",
                ],
                "message": (
                    "Actual chatbot output "
                    "is empty."
                ),
            }
        )

    # =====================================================
    # TEST SUITE VALIDATION
    # =====================================================

    if "test_suite" in df.columns:

        invalid_suite_mask = (
            df["test_suite"].ne("")
            &
            ~df["test_suite"].isin(
                VALID_TEST_SUITES
            )
        )

    else:

        invalid_suite_mask = pd.Series(
            False,
            index=df.index,
        )

    for index in df.index[
        invalid_suite_mask
    ]:

        invalid_rows.add(
            index
        )

        issues.append(
            {
                "severity": "ERROR",
                "row": int(index) + 2,
                "test_id": df.at[
                    index,
                    "id",
                ],
                "message": (
                    "Unknown test suite: "
                    f"{df.at[index, 'test_suite']}"
                ),
            }
        )

    # =====================================================
    # SUITE-AWARE TEST TYPE VALIDATION
    # =====================================================

    invalid_type_indexes = []

    for index, row in (
        df.iterrows()
    ):

        test_type = (
            normalize_value(
                row.get(
                    "test_type",
                    "",
                )
            )
        )

        test_suite = (
            normalize_value(
                row.get(
                    "test_suite",
                    "",
                )
            )
            if "test_suite"
            in df.columns
            else ""
        )

        # If suite itself is invalid, it already has
        # a dedicated validation issue. Avoid adding
        # a second confusing type issue here.
        if (
            test_suite
            and test_suite
            not in VALID_TEST_SUITES
        ):
            continue

        valid_types = (
            valid_types_for_suite(
                test_suite
            )
        )

        if (
            not test_type
            or test_type
            not in valid_types
        ):

            invalid_rows.add(
                index
            )

            invalid_type_indexes.append(
                index
            )

            suite_label = (
                test_suite
                if test_suite
                else "legacy/quality"
            )

            issues.append(
                {
                    "severity": "ERROR",
                    "row": int(index) + 2,
                    "test_id": row.get(
                        "id",
                        None,
                    ),
                    "message": (
                        f"Unknown test type "
                        f"'{test_type}' for "
                        f"suite '{suite_label}'."
                    ),
                }
            )

    # =====================================================
    # SUMMARY
    # =====================================================

    total_rows = len(
        df
    )

    valid_rows = (
        total_rows
        - len(
            invalid_rows
        )
    )

    duplicate_count = int(
        duplicate_mask.sum()
    )

    missing_actual_count = int(
        empty_actual.sum()
    )

    invalid_type_count = len(
        invalid_type_indexes
    )

    invalid_suite_count = int(
        invalid_suite_mask.sum()
    )

    can_evaluate = (
        total_rows > 0
        and valid_rows > 0
    )

    return {
        "valid": (
            len(issues) == 0
        ),
        "can_evaluate": (
            can_evaluate
        ),
        "dataframe": df,
        "invalid_row_indexes": (
            invalid_rows
        ),
        "summary": {
            "total_rows":
                total_rows,

            "valid_rows":
                valid_rows,

            "invalid_rows":
                len(
                    invalid_rows
                ),

            "duplicate_ids":
                duplicate_count,

            "missing_actual_outputs":
                missing_actual_count,

            "invalid_test_types":
                invalid_type_count,

            "invalid_test_suites":
                invalid_suite_count,
        },
        "issues": issues,
    }