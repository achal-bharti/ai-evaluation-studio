from providers.copilot_model import (
    CopilotDeepEvalModel,
)
from providers.gemini_model import (
    GeminiDeepEvalModel,
)
from providers.groq_model import (
    GroqDeepEvalModel,
)


JUDGE_PROVIDERS = [
    "GitHub Copilot CLI",
    "Gemini",
    "Groq",
]


def create_judge(
    provider: str,
    model_name: str | None = None,
):
    """
    Create the DeepEval judge selected by the user.
    """

    normalized = (
        str(provider)
        .strip()
        .lower()
    )

    if normalized in {
        "github copilot cli",
        "copilot",
        "copilot cli",
    }:
        return CopilotDeepEvalModel()

    if normalized == "gemini":
        return GeminiDeepEvalModel(
            model_name=model_name
        )

    if normalized == "groq":
        return GroqDeepEvalModel(
            model_name=model_name
        )

    raise ValueError(
        "Unsupported judge provider: "
        f"{provider}"
    )