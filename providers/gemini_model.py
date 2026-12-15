import json
import os
from typing import Any

from deepeval.models import DeepEvalBaseLLM
from dotenv import load_dotenv
from google import genai


load_dotenv()


class GeminiDeepEvalModel(DeepEvalBaseLLM):

    def __init__(
        self,
        model_name: str | None = None,
    ):
        self.model_name = (
            model_name
            or os.getenv(
                "GEMINI_MODEL",
                "gemini-3.1-flash-lite",
            )
        )

        api_key = os.getenv(
            "GEMINI_API_KEY"
        )

        if not api_key:
            raise ValueError(
                "GEMINI_API_KEY is not configured."
            )

        self.client = genai.Client(
            api_key=api_key
        )

        self.last_usage = {}
        self.last_latency_ms = None

    def load_model(self):
        return self.client

    def get_model_name(self) -> str:
        return self.model_name

    def generate(
        self,
        prompt: str,
        schema: Any = None,
    ):
        response = (
            self.client.models.generate_content(
                model=self.model_name,
                contents=prompt,
            )
        )

        text = str(
            response.text or ""
        ).strip()

        usage = getattr(
            response,
            "usage_metadata",
            None,
        )

        if usage:
            self.last_usage = {
                "input_tokens": getattr(
                    usage,
                    "prompt_token_count",
                    0,
                )
                or 0,
                "output_tokens": getattr(
                    usage,
                    "candidates_token_count",
                    0,
                )
                or 0,
                "total_tokens": getattr(
                    usage,
                    "total_token_count",
                    0,
                )
                or 0,
            }

        if schema is None:
            return text

        return self._parse_schema(
            text=text,
            schema=schema,
        )

    async def a_generate(
        self,
        prompt: str,
        schema: Any = None,
    ):
        return self.generate(
            prompt=prompt,
            schema=schema,
        )

    @staticmethod
    def _parse_schema(
        text: str,
        schema: Any,
    ):
        cleaned = text.strip()

        if cleaned.startswith(
            "```json"
        ):
            cleaned = cleaned[7:]

        elif cleaned.startswith(
            "```"
        ):
            cleaned = cleaned[3:]

        if cleaned.endswith(
            "```"
        ):
            cleaned = cleaned[:-3]

        cleaned = cleaned.strip()

        data = json.loads(
            cleaned
        )

        if hasattr(
            schema,
            "model_validate",
        ):
            return schema.model_validate(
                data
            )

        return schema(
            **data
        )