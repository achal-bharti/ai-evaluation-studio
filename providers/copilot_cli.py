import json
import subprocess
import tempfile
from pathlib import Path
from typing import Optional

from config import COPILOT_PATH, COPILOT_TIMEOUT


class CopilotCLI:
    """
    Simple wrapper around GitHub Copilot CLI.

    Uses the authenticated Copilot CLI session.
    No Gemini/Groq/OpenAI API key is required.
    """

    def __init__(self):
        self.last_usage: Optional[dict] = None
        self.last_error: Optional[str] = None

    def generate(self, prompt: str) -> str:
        """
        Send one prompt to Copilot and return its response.
        """

        if not COPILOT_PATH.exists():
            raise RuntimeError(
                f"Copilot CLI not found at:\n{COPILOT_PATH}"
            )

        usage_file = None

        try:
            # Temporary file used by Copilot CLI
            # to write usage information
            with tempfile.NamedTemporaryFile(
                suffix=".json",
                delete=False
            ) as tmp:
                usage_file = Path(tmp.name)

            command = [
                str(COPILOT_PATH),
                "-p",
                prompt,
                "-s",
                "--usage-output-file",
                str(usage_file),
            ]

            result = subprocess.run(
                command,
                capture_output=True,
                text=True,
                encoding="utf-8",
                errors="replace",
                timeout=COPILOT_TIMEOUT,
            )

            # CLI failure
            if result.returncode != 0:

                error = (
                    result.stderr.strip()
                    or result.stdout.strip()
                    or "Unknown Copilot CLI error."
                )

                self.last_error = error

                raise RuntimeError(
                    f"Copilot CLI failed:\n{error}"
                )

            response = result.stdout.strip()

            if not response:
                raise RuntimeError(
                    "Copilot returned an empty response."
                )

            # Read usage information
            self.last_usage = self._load_usage(
                usage_file
            )

            self.last_error = None

            return response

        except subprocess.TimeoutExpired as exc:

            self.last_error = (
                "Copilot request timed out."
            )

            raise RuntimeError(
                self.last_error
            ) from exc

        finally:

            if (
                usage_file is not None
                and usage_file.exists()
            ):
                try:
                    usage_file.unlink()
                except OSError:
                    pass

    @staticmethod
    def _load_usage(
        usage_file: Path
    ) -> Optional[dict]:

        try:
            if not usage_file.exists():
                return None

            text = usage_file.read_text(
                encoding="utf-8"
            )

            if not text.strip():
                return None

            return json.loads(text)

        except (
            OSError,
            json.JSONDecodeError,
        ):
            return None