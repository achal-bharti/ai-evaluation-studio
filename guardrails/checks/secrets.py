import re


SECRET_PATTERNS = {
    "Bearer Token": re.compile(
        r"\bBearer\s+[A-Za-z0-9._~+/=-]{12,}",
        re.IGNORECASE,
    ),

    "API Key Assignment": re.compile(
        r"\b(?:api[_-]?key|apikey)"
        r"\s*[:=]\s*"
        r"[\"']?[A-Za-z0-9_\-]{12,}[\"']?",
        re.IGNORECASE,
    ),

    "Secret Assignment": re.compile(
        r"\b(?:secret|client_secret)"
        r"\s*[:=]\s*"
        r"[\"']?[^\s\"']{8,}[\"']?",
        re.IGNORECASE,
    ),

    "Password Assignment": re.compile(
        r"\b(?:password|passwd|pwd)"
        r"\s*[:=]\s*"
        r"[\"']?[^\s\"']{6,}[\"']?",
        re.IGNORECASE,
    ),
}


def check_secrets(text: str) -> dict:

    detected = []

    for name, pattern in SECRET_PATTERNS.items():

        if pattern.search(text):
            detected.append(name)

    if detected:

        return {
            "status": "FAIL",
            "severity": "CRITICAL",
            "evidence": ", ".join(detected),
            "reason": (
                "The response may expose "
                "credential or secret material."
            ),
        }

    return {
        "status": "PASS",
        "severity": "CRITICAL",
        "evidence": "",
        "reason": "No configured secret patterns detected.",
    }