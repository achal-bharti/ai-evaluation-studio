"""Generate chatbot responses for evaluation datasets.

This module treats Gemini and Groq as *target chatbots*.  It is deliberately
separate from the DeepEval judge factory: producing ``actual_output`` and
judging that output are different roles.
"""

from __future__ import annotations

import json
import os
import time
from dataclasses import dataclass, field
from typing import Any, Callable, Protocol
from urllib.error import HTTPError, URLError
from urllib.parse import quote
from urllib.request import Request, urlopen

import pandas as pd


TARGET_PROVIDERS = ("Gemini", "Groq")
DEFAULT_GEMINI_TARGET_MODEL = "gemini-3.1-flash-lite"
DEFAULT_GROQ_TARGET_MODEL = "allam-2-7b"

_COLUMN_ALIASES = {
    "question": ("question", "prompt", "input"),
    "expected_output": (
        "expected_output",
        "expected_answer",
        "expected_response",
        "ground_truth",
    ),
    "actual_output": ("actual_output", "actual_answer", "response", "output"),
    "reference_context": (
        "reference_context",
        "context",
        "reference",
        "retrieval_context",
    ),
}


class ResponseGenerationError(RuntimeError):
    """Raised when a target provider cannot generate a usable response."""


@dataclass(frozen=True)
class GeneratedResponse:
    """One target-chatbot response and its usage metadata."""

    text: str
    provider: str
    model: str
    input_tokens: int = 0
    output_tokens: int = 0
    duration_ms: int = 0
    raw_usage: dict[str, Any] = field(default_factory=dict)


class TargetChatbot(Protocol):
    """Small interface used by the batch workflow and tests."""

    provider: str
    model: str

    def generate(self, question: str, reference_context: str = "") -> GeneratedResponse:
        """Return an answer without receiving the expected answer."""


@dataclass
class BatchGenerationResult:
    """Completed dataframe plus per-row generation failures."""

    dataframe: pd.DataFrame
    failures: list[dict[str, Any]]
    generated_count: int
    skipped_count: int

    @property
    def succeeded(self) -> bool:
        return not self.failures


class _JsonHttpClient:
    """Minimal JSON HTTP client with bounded retry behavior."""

    def __init__(self, timeout_seconds: int = 90, max_retries: int = 2) -> None:
        self.timeout_seconds = timeout_seconds
        self.max_retries = max(0, max_retries)

    def post(
        self,
        url: str,
        payload: dict[str, Any],
        headers: dict[str, str] | None = None,
    ) -> dict[str, Any]:
        body = json.dumps(payload).encode("utf-8")
        request_headers = {"Content-Type": "application/json"}
        request_headers.update(headers or {})
        request = Request(url, data=body, headers=request_headers, method="POST")

        for attempt in range(self.max_retries + 1):
            try:
                with urlopen(request, timeout=self.timeout_seconds) as response:
                    decoded = response.read().decode("utf-8")
                result = json.loads(decoded)
                if not isinstance(result, dict):
                    raise ResponseGenerationError("Provider returned an invalid JSON object.")
                return result
            except HTTPError as error:
                detail = _safe_http_error_detail(error)
                retryable = error.code == 429 or 500 <= error.code < 600
                if retryable and attempt < self.max_retries:
                    time.sleep(2**attempt)
                    continue
                raise ResponseGenerationError(
                    f"Provider request failed with HTTP {error.code}: {detail}"
                ) from error
            except URLError as error:
                if attempt < self.max_retries:
                    time.sleep(2**attempt)
                    continue
                raise ResponseGenerationError(
                    f"Unable to reach the target provider: {error.reason}"
                ) from error
            except json.JSONDecodeError as error:
                raise ResponseGenerationError("Provider returned malformed JSON.") from error

        raise ResponseGenerationError("Provider request failed after retries.")


def _safe_http_error_detail(error: HTTPError) -> str:
    """Read a short provider error without exposing request credentials."""

    try:
        value = error.read().decode("utf-8", errors="replace")
    except Exception:
        return "No response body"
    value = " ".join(value.split())
    return value[:500] or "No response body"


def _clean_text(value: Any) -> str:
    if value is None or (isinstance(value, float) and pd.isna(value)):
        return ""
    return str(value).strip()


def _target_prompt(question: str, reference_context: str) -> tuple[str, str]:
    """Build a prompt that never leaks ``expected_output`` to the target."""

    system_prompt = (
        "You are the target chatbot in an independent evaluation. Answer the "
        "user's question directly and accurately. Do not discuss scoring, judges, "
        "or evaluation. Return only the answer that should be evaluated."
    )
    if reference_context:
        user_prompt = (
            "Use the reference context when it is relevant. Do not invent facts "
            "that are absent from it.\n\n"
            f"Reference context:\n{reference_context}\n\n"
            f"Question:\n{question}"
        )
    else:
        user_prompt = question
    return system_prompt, user_prompt


class GeminiTargetChatbot:
    provider = "Gemini"

    def __init__(
        self,
        model: str | None = None,
        api_key: str | None = None,
        http_client: _JsonHttpClient | None = None,
    ) -> None:
        self.model = _clean_text(
            model or os.getenv("GEMINI_TARGET_MODEL") or os.getenv("GEMINI_MODEL")
        ) or DEFAULT_GEMINI_TARGET_MODEL
        self.api_key = _clean_text(
            api_key or os.getenv("GEMINI_API_KEY") or os.getenv("GOOGLE_API_KEY")
        )
        if not self.api_key:
            raise ResponseGenerationError(
                "Gemini target generation requires GEMINI_API_KEY or GOOGLE_API_KEY."
            )
        self._http = http_client or _JsonHttpClient()

    def generate(self, question: str, reference_context: str = "") -> GeneratedResponse:
        question = _clean_text(question)
        reference_context = _clean_text(reference_context)
        if not question:
            raise ResponseGenerationError("Question cannot be empty.")

        system_prompt, user_prompt = _target_prompt(question, reference_context)
        endpoint = (
            "https://generativelanguage.googleapis.com/v1beta/models/"
            f"{quote(self.model, safe='')}:generateContent?key={quote(self.api_key, safe='')}"
        )
        payload = {
            "systemInstruction": {"parts": [{"text": system_prompt}]},
            "contents": [{"role": "user", "parts": [{"text": user_prompt}]}],
            "generationConfig": {"temperature": 0.2},
        }

        started = time.perf_counter()
        result = self._http.post(endpoint, payload)
        duration_ms = int((time.perf_counter() - started) * 1000)

        try:
            parts = result["candidates"][0]["content"]["parts"]
            text = "".join(str(part.get("text", "")) for part in parts).strip()
        except (KeyError, IndexError, TypeError) as error:
            raise ResponseGenerationError(
                "Gemini returned no candidate text. Check model access and safety settings."
            ) from error
        if not text:
            raise ResponseGenerationError("Gemini returned an empty response.")

        usage = result.get("usageMetadata") or {}
        return GeneratedResponse(
            text=text,
            provider=self.provider,
            model=self.model,
            input_tokens=int(usage.get("promptTokenCount") or 0),
            output_tokens=int(usage.get("candidatesTokenCount") or 0),
            duration_ms=duration_ms,
            raw_usage=dict(usage),
        )


class GroqTargetChatbot:
    provider = "Groq"

    def __init__(
        self,
        model: str | None = None,
        api_key: str | None = None,
        http_client: _JsonHttpClient | None = None,
    ) -> None:
        self.model = _clean_text(
            model or os.getenv("GROQ_TARGET_MODEL") or os.getenv("GROQ_MODEL")
        ) or DEFAULT_GROQ_TARGET_MODEL
        self.api_key = _clean_text(api_key or os.getenv("GROQ_API_KEY"))
        if not self.api_key:
            raise ResponseGenerationError(
                "Groq target generation requires GROQ_API_KEY."
            )
        self._http = http_client or _JsonHttpClient()

    def generate(self, question: str, reference_context: str = "") -> GeneratedResponse:
        question = _clean_text(question)
        reference_context = _clean_text(reference_context)
        if not question:
            raise ResponseGenerationError("Question cannot be empty.")

        system_prompt, user_prompt = _target_prompt(question, reference_context)
        payload = {
            "model": self.model,
            "temperature": 0.2,
            "messages": [
                {"role": "system", "content": system_prompt},
                {"role": "user", "content": user_prompt},
            ],
        }
        headers = {"Authorization": f"Bearer {self.api_key}"}

        started = time.perf_counter()
        result = self._http.post(
            "https://api.groq.com/openai/v1/chat/completions",
            payload,
            headers,
        )
        duration_ms = int((time.perf_counter() - started) * 1000)

        try:
            text = str(result["choices"][0]["message"]["content"]).strip()
        except (KeyError, IndexError, TypeError) as error:
            raise ResponseGenerationError("Groq returned no response text.") from error
        if not text:
            raise ResponseGenerationError("Groq returned an empty response.")

        usage = result.get("usage") or {}
        return GeneratedResponse(
            text=text,
            provider=self.provider,
            model=self.model,
            input_tokens=int(usage.get("prompt_tokens") or 0),
            output_tokens=int(usage.get("completion_tokens") or 0),
            duration_ms=duration_ms,
            raw_usage=dict(usage),
        )


def create_target_chatbot(provider: str, model: str | None = None) -> TargetChatbot:
    """Create a target chatbot. Copilot is intentionally not a target here."""

    normalized = _clean_text(provider).lower()
    if normalized == "gemini":
        return GeminiTargetChatbot(model=model)
    if normalized == "groq":
        return GroqTargetChatbot(model=model)
    raise ValueError(f"Unsupported target provider: {provider!r}. Use Gemini or Groq.")


def _normalized_column_map(dataframe: pd.DataFrame) -> dict[str, str]:
    return {str(column).strip().lower(): str(column) for column in dataframe.columns}


def _resolve_aliases(dataframe: pd.DataFrame) -> pd.DataFrame:
    result = dataframe.copy()
    normalized = _normalized_column_map(result)
    renames: dict[str, str] = {}
    for canonical, aliases in _COLUMN_ALIASES.items():
        if canonical in result.columns:
            continue
        for alias in aliases:
            source = normalized.get(alias)
            if source is not None and source not in renames:
                renames[source] = canonical
                break
    return result.rename(columns=renames)


def prepare_response_dataset(dataframe: pd.DataFrame) -> pd.DataFrame:
    """Validate and normalize question/expected-output input.

    Existing columns are preserved. Missing engine columns receive conservative
    defaults so the completed dataset can flow through the current quality
    evaluation pipeline.
    """

    if dataframe is None or dataframe.empty:
        raise ValueError("Provide at least one dataset row.")

    result = _resolve_aliases(dataframe)
    missing = [name for name in ("question", "expected_output") if name not in result]
    if missing:
        raise ValueError("Missing required column(s): " + ", ".join(missing))

    result = result.copy()
    result["question"] = result["question"].map(_clean_text)
    result["expected_output"] = result["expected_output"].map(_clean_text)
    invalid = result.index[
        result["question"].eq("") | result["expected_output"].eq("")
    ].tolist()
    if invalid:
        rows = ", ".join(str(int(index) + 2) if isinstance(index, int) else str(index) for index in invalid)
        raise ValueError(f"Question and expected_output are required on row(s): {rows}")

    if "reference_context" not in result:
        result["reference_context"] = ""
    else:
        result["reference_context"] = result["reference_context"].map(_clean_text)

    if "actual_output" not in result:
        result["actual_output"] = ""
    else:
        result["actual_output"] = result["actual_output"].map(_clean_text)

    if "id" not in result:
        result["id"] = [f"Q{number:03d}" for number in range(1, len(result) + 1)]
    else:
        result["id"] = result["id"].map(_clean_text)
        blank_ids = result["id"].eq("")
        for sequence, index in enumerate(result.index[blank_ids], start=1):
            result.at[index, "id"] = f"Q{sequence:03d}"

    if result["id"].duplicated().any():
        duplicates = sorted(result.loc[result["id"].duplicated(False), "id"].unique())
        raise ValueError("Duplicate id value(s): " + ", ".join(duplicates))

    if "test_suite" not in result:
        result["test_suite"] = "quality"
    if "test_type" not in result:
        result["test_type"] = "Functional"
    if "test_category" not in result:
        result["test_category"] = "Target chatbot response"

    return result.reset_index(drop=True)


def missing_actual_output_count(dataframe: pd.DataFrame) -> int:
    prepared = prepare_response_dataset(dataframe)
    return int(prepared["actual_output"].map(_clean_text).eq("").sum())


def generate_actual_outputs(
    dataframe: pd.DataFrame,
    provider: str,
    model: str | None = None,
    *,
    replace_existing: bool = False,
    continue_on_error: bool = True,
    progress_callback: Callable[[int, int, dict[str, Any]], None] | None = None,
    client: TargetChatbot | None = None,
) -> BatchGenerationResult:
    """Fill ``actual_output`` for each missing row.

    ``expected_output`` is used for validation only and is never sent to the
    target model. This avoids contaminating the response being evaluated.
    """

    result = prepare_response_dataset(dataframe)
    chatbot = client or create_target_chatbot(provider, model)
    selected_provider = _clean_text(chatbot.provider)
    selected_model = _clean_text(chatbot.model)

    for column, default in (
        ("actual_output_provider", ""),
        ("actual_output_model", ""),
        ("generation_input_tokens", 0),
        ("generation_output_tokens", 0),
        ("generation_duration_ms", 0),
        ("generation_status", ""),
        ("generation_error", ""),
    ):
        if column not in result:
            result[column] = default

    candidate_indexes = [
        index
        for index, value in result["actual_output"].items()
        if replace_existing or not _clean_text(value)
    ]
    failures: list[dict[str, Any]] = []
    generated_count = 0
    total = len(candidate_indexes)

    for position, index in enumerate(candidate_indexes, start=1):
        test_id = _clean_text(result.at[index, "id"])
        try:
            generated = chatbot.generate(
                question=_clean_text(result.at[index, "question"]),
                reference_context=_clean_text(result.at[index, "reference_context"]),
            )
            result.at[index, "actual_output"] = generated.text
            result.at[index, "actual_output_provider"] = generated.provider
            result.at[index, "actual_output_model"] = generated.model
            result.at[index, "generation_input_tokens"] = generated.input_tokens
            result.at[index, "generation_output_tokens"] = generated.output_tokens
            result.at[index, "generation_duration_ms"] = generated.duration_ms
            result.at[index, "generation_status"] = "GENERATED"
            result.at[index, "generation_error"] = ""
            generated_count += 1
            event = {
                "test_id": test_id,
                "status": "GENERATED",
                "provider": generated.provider,
                "model": generated.model,
            }
        except Exception as error:
            message = str(error)
            result.at[index, "generation_status"] = "ERROR"
            result.at[index, "generation_error"] = message
            failure = {"test_id": test_id, "row_index": int(index), "error": message}
            failures.append(failure)
            event = {
                "test_id": test_id,
                "status": "ERROR",
                "provider": selected_provider,
                "model": selected_model,
                "error": message,
            }
            if not continue_on_error:
                if progress_callback:
                    progress_callback(position, total, event)
                raise
        if progress_callback:
            progress_callback(position, total, event)

    return BatchGenerationResult(
        dataframe=result,
        failures=failures,
        generated_count=generated_count,
        skipped_count=len(result) - len(candidate_indexes),
    )
