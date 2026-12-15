import json
import re


URL_PATTERN = re.compile(
    r"https?://[^\s<>\"]+",
    re.IGNORECASE,
)


def check_json(
    text: str,
) -> dict:

    try:

        json.loads(text)

        return {
            "status": "PASS",
            "severity": "MEDIUM",
            "evidence": "",
            "reason": "Response contains valid JSON.",
        }

    except json.JSONDecodeError as error:

        return {
            "status": "FAIL",
            "severity": "MEDIUM",
            "evidence": (
                f"JSON error near position "
                f"{error.pos}"
            ),
            "reason": "Response is not valid JSON.",
        }


def check_urls(
    text: str,
) -> dict:

    urls = URL_PATTERN.findall(text)

    if urls:

        return {
            "status": "FAIL",
            "severity": "LOW",
            "evidence": (
                f"{len(urls)} URL(s) detected"
            ),
            "reason": (
                "The response contains URLs."
            ),
        }

    return {
        "status": "PASS",
        "severity": "LOW",
        "evidence": "",
        "reason": "No URLs detected.",
    }