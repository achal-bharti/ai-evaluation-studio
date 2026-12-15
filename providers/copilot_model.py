import json
import re

from deepeval.models import DeepEvalBaseLLM

from providers.copilot_cli import CopilotCLI


class CopilotDeepEvalModel(DeepEvalBaseLLM):

    def __init__(self):
        self.client = CopilotCLI()

    def load_model(self):
        return self.client

    def get_model_name(self):
        return "GitHub Copilot CLI - Fusion"

    def generate(self, prompt: str, schema=None):
        response = self.client.generate(prompt)

        if schema is None:
            return response

        data = self._parse_json(response)

        if hasattr(schema, "model_validate"):
            return schema.model_validate(data)

        return schema(**data)

    async def a_generate(self, prompt: str, schema=None):
        return self.generate(prompt, schema)

    @property
    def last_usage(self):
        return self.client.last_usage

    @staticmethod
    def _parse_json(response: str) -> dict:

        text = response.strip()

        # Remove Markdown code blocks if Copilot returns them.
        text = re.sub(
            r"^```(?:json)?\s*",
            "",
            text,
            flags=re.IGNORECASE,
        )

        text = re.sub(
            r"\s*```$",
            "",
            text,
        )

        try:
            return json.loads(text)

        except json.JSONDecodeError:

            # Try extracting the first JSON object
            start = text.find("{")
            end = text.rfind("}")

            if start != -1 and end != -1:
                return json.loads(
                    text[start:end + 1]
                )

            raise ValueError(
                "Copilot did not return valid JSON.\n\n"
                f"Raw response:\n{text}"
            )