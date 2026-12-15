from deepeval.metrics import GEval
from deepeval.test_case import LLMTestCaseParams


CORRECTNESS_THRESHOLD = 0.70


def create_correctness_metric(model):

    return GEval(
        name="Correctness",

        criteria=(
            "Determine whether the actual chatbot response "
            "is factually and semantically correct relative "
            "to the expected answer. "
            "Accept different wording when the meaning is "
            "equivalent. Penalize contradictions, incorrect "
            "facts, incorrect numbers, incorrect dates, "
            "incorrect restrictions, or unsupported claims."
        ),

        evaluation_params=[
            LLMTestCaseParams.INPUT,
            LLMTestCaseParams.ACTUAL_OUTPUT,
            LLMTestCaseParams.EXPECTED_OUTPUT,
        ],

        threshold=CORRECTNESS_THRESHOLD,

        model=model,
    )