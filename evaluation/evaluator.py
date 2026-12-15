from deepeval.test_case import LLMTestCase

from providers.copilot_model import CopilotDeepEvalModel
from evaluation.metrics.correctness import create_correctness_metric


def evaluate_test_case(
    question: str,
    expected_output: str,
    actual_output: str,
):

    judge = CopilotDeepEvalModel()

    test_case = LLMTestCase(
        input=question,
        expected_output=expected_output,
        actual_output=actual_output,
    )

    metric = create_correctness_metric(judge)

    try:

        metric.measure(test_case)

        score = metric.score

        passed = (
            score is not None
            and score >= metric.threshold
        )

        return {
            "status": "EVALUATED",
            "score": score,
            "threshold": metric.threshold,
            "passed": passed,
            "reason": metric.reason,
            "usage": judge.last_usage,
            "error": None,
        }

    except Exception as error:

        return {
            "status": "NOT_EVALUATED",
            "score": None,
            "threshold": metric.threshold,
            "passed": None,
            "reason": None,
            "usage": judge.last_usage,
            "error": str(error),
        }