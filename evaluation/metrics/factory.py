from deepeval.metrics import GEval
from deepeval.test_case import (
    LLMTestCaseParams,
)


# =========================================================
# PARAMETER MAP
# =========================================================

PARAMETER_MAP = {
    "input":
        LLMTestCaseParams.INPUT,

    "actual_output":
        LLMTestCaseParams.ACTUAL_OUTPUT,

    "expected_output":
        LLMTestCaseParams.EXPECTED_OUTPUT,

    "context":
        LLMTestCaseParams.CONTEXT,
}


DEFAULT_REQUIRED_FIELDS = [
    "input",
    "actual_output",
    "expected_output",
]


# =========================================================
# VALIDATION
# =========================================================

def validate_metric_config(
    name: str,
    config: dict,
) -> None:

    if not name.strip():
        raise ValueError(
            "Metric name cannot be empty."
        )

    instructions = str(
        config.get(
            "instructions",
            ""
        )
    ).strip()

    if not instructions:
        raise ValueError(
            f"Metric '{name}' requires "
            "evaluation instructions."
        )

    threshold = float(
        config.get(
            "threshold",
            0.70,
        )
    )

    if not 0.0 <= threshold <= 1.0:
        raise ValueError(
            f"Metric '{name}' threshold "
            "must be between 0 and 1."
        )

    required_fields = (
        config.get(
            "required_fields",
            DEFAULT_REQUIRED_FIELDS,
        )
    )

    unknown_fields = [
        field
        for field in required_fields
        if field not in PARAMETER_MAP
    ]

    if unknown_fields:
        raise ValueError(
            f"Metric '{name}' contains "
            "unsupported required fields: "
            + ", ".join(
                unknown_fields
            )
        )


# =========================================================
# CREATE G-EVAL METRIC
# =========================================================

def create_metric(
    name: str,
    config: dict,
    model,
):
    """
    Create a DeepEval GEval metric.

    The model is supplied externally, so this works with:

    - GitHub Copilot CLI
    - Gemini
    - Groq
    - future custom DeepEval judges
    """

    validate_metric_config(
        name=name,
        config=config,
    )

    required_fields = (
        config.get(
            "required_fields",
            DEFAULT_REQUIRED_FIELDS,
        )
    )

    evaluation_params = [
        PARAMETER_MAP[field]
        for field in required_fields
    ]

    return GEval(
        name=name,
        criteria=config[
            "instructions"
        ],
        evaluation_params=(
            evaluation_params
        ),
        threshold=float(
            config.get(
                "threshold",
                0.70,
            )
        ),
        model=model,
    )


# =========================================================
# CREATE CUSTOM METRIC CONFIGURATION
# =========================================================

def create_custom_metric_config(
    name: str,
    description: str,
    instructions: str,
    threshold: float = 0.70,
    required_fields: list[str] | None = None,
    enabled: bool = True,
) -> dict:
    """
    Build a custom GEval metric configuration.

    Example:

        create_custom_metric_config(
            name="Brand Tone",
            description=(
                "Checks whether the answer follows "
                "the required brand communication style."
            ),
            instructions=(
                "Evaluate whether the response is "
                "professional, concise and respectful."
            ),
            threshold=0.75,
            required_fields=[
                "input",
                "actual_output",
            ],
        )
    """

    if required_fields is None:
        required_fields = [
            "input",
            "actual_output",
        ]

    config = {
        "description":
            str(description).strip(),

        "instructions":
            str(instructions).strip(),

        "threshold":
            float(threshold),

        "required_fields":
            list(required_fields),

        "enabled":
            bool(enabled),

        "custom":
            True,
    }

    validate_metric_config(
        name=name,
        config=config,
    )

    return config