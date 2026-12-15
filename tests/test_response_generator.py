from __future__ import annotations

import pandas as pd
import pytest

from providers.response_generator import (
    GeneratedResponse,
    generate_actual_outputs,
    missing_actual_output_count,
    prepare_response_dataset,
)


class FakeTarget:
    provider = "Gemini"
    model = "fake-gemini"

    def __init__(self) -> None:
        self.calls: list[tuple[str, str]] = []

    def generate(self, question: str, reference_context: str = "") -> GeneratedResponse:
        self.calls.append((question, reference_context))
        return GeneratedResponse(
            text=f"answer to {question}",
            provider=self.provider,
            model=self.model,
            input_tokens=5,
            output_tokens=3,
            duration_ms=10,
        )


def test_prepare_accepts_expected_answer_and_context_aliases() -> None:
    source = pd.DataFrame(
        [{"prompt": "Q?", "expected_answer": "A", "context": "C"}]
    )
    result = prepare_response_dataset(source)
    assert result.loc[0, "question"] == "Q?"
    assert result.loc[0, "expected_output"] == "A"
    assert result.loc[0, "reference_context"] == "C"
    assert result.loc[0, "actual_output"] == ""
    assert result.loc[0, "test_suite"] == "quality"


def test_generation_fills_only_missing_outputs() -> None:
    source = pd.DataFrame(
        [
            {"question": "First?", "expected_output": "One"},
            {
                "question": "Second?",
                "expected_output": "Two",
                "actual_output": "Already present",
            },
        ]
    )
    target = FakeTarget()
    result = generate_actual_outputs(source, "Gemini", client=target)
    assert result.generated_count == 1
    assert result.skipped_count == 1
    assert target.calls == [("First?", "")]
    assert result.dataframe.loc[0, "actual_output"] == "answer to First?"
    assert result.dataframe.loc[1, "actual_output"] == "Already present"
    assert result.dataframe.loc[0, "actual_output_provider"] == "Gemini"
    assert missing_actual_output_count(result.dataframe) == 0


def test_expected_output_is_not_passed_to_target() -> None:
    secret_expected = "DO NOT LEAK THIS GROUND TRUTH"
    source = pd.DataFrame(
        [
            {
                "question": "Question only",
                "expected_output": secret_expected,
                "reference_context": "Allowed context",
            }
        ]
    )
    target = FakeTarget()
    generate_actual_outputs(source, "Gemini", client=target)
    flattened = " ".join(part for call in target.calls for part in call)
    assert secret_expected not in flattened
    assert target.calls == [("Question only", "Allowed context")]


def test_duplicate_ids_are_rejected() -> None:
    source = pd.DataFrame(
        [
            {"id": "Q1", "question": "A?", "expected_output": "A"},
            {"id": "Q1", "question": "B?", "expected_output": "B"},
        ]
    )
    with pytest.raises(ValueError, match="Duplicate id"):
        prepare_response_dataset(source)


def test_blank_required_value_is_rejected() -> None:
    source = pd.DataFrame([{"question": "", "expected_output": "A"}])
    with pytest.raises(ValueError, match="required"):
        prepare_response_dataset(source)
