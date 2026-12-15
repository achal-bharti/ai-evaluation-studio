import json
import os
from typing import Any

from deepeval.models import DeepEvalBaseLLM
from dotenv import load_dotenv
from groq import Groq


load_dotenv()


class GroqDeepEvalModel(DeepEvalBaseLLM):

    def __init__(
        self,
        model_name: str | None = None,
    ):
        self.model_name = (
            model_name
            or os.getenv(
                "GROQ_MODEL",
                "openai/gpt-oss-20b",
            )
        )

        api_key = os.getenv(
            "GROQ_API_KEY"
        )

        if not api_key:
            raise ValueError(
                "GROQ_API_KEY is not configured."
            )

        self.client = Groq(
            api_key=api_key
        )

        self.last_usage = {}

    # =====================================================
    # DEEPEVAL MODEL
    # =====================================================

    def load_model(self):
        return self.client

    def get_model_name(self) -> str:
        return self.model_name

    # =====================================================
    # GENERATE
    # =====================================================

    def generate(
        self,
        prompt: str,
        schema: Any = None,
    ):
        response = (
            self.client
            .chat
            .completions
            .create(
                model=self.model_name,
                messages=[
                    {
                        "role": "user",
                        "content": prompt,
                    }
                ],
                temperature=0.0,
            )
        )

        text = str(
            response
            .choices[0]
            .message
            .content
            or ""
        ).strip()

        # =================================================
        # USAGE
        # =================================================

        usage = getattr(
            response,
            "usage",
            None,
        )

        if usage:
            self.last_usage = {
                "input_tokens": (
                    getattr(
                        usage,
                        "prompt_tokens",
                        0,
                    )
                    or 0
                ),
                "output_tokens": (
                    getattr(
                        usage,
                        "completion_tokens",
                        0,
                    )
                    or 0
                ),
                "total_tokens": (
                    getattr(
                        usage,
                        "total_tokens",
                        0,
                    )
                    or 0
                ),
            }

        # =================================================
        # NORMAL TEXT RESPONSE
        # =================================================

        if schema is None:
            return text

        # =================================================
        # STRUCTURED DEEPEVAL RESPONSE
        # =================================================

        return self._parse_schema(
            text=text,
            schema=schema,
        )

    # =====================================================
    # ASYNC GENERATE
    # =====================================================

    async def a_generate(
        self,
        prompt: str,
        schema: Any = None,
    ):
        return self.generate(
            prompt=prompt,
            schema=schema,
        )

    # =====================================================
    # JSON / PYDANTIC PARSING
    # =====================================================

    @staticmethod
    def _parse_schema(
        text: str,
        schema: Any,
    ):
        cleaned = text.strip()

        # Remove Markdown JSON fence.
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

        # Pydantic v2
        if hasattr(
            schema,
            "model_validate",
        ):
            return schema.model_validate(
                data
            )

        # Fallback
        return schema(
            **data
        )