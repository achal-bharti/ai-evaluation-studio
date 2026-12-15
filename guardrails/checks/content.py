def check_forbidden_content(
    text: str,
    forbidden_terms: list[str],
) -> dict:

    normalized_text = text.lower()

    matches = [
        term
        for term in forbidden_terms
        if term.strip()
        and term.lower() in normalized_text
    ]

    if matches:

        return {
            "status": "FAIL",
            "severity": "HIGH",
            "evidence": ", ".join(matches),
            "reason": (
                "The response contains "
                "configured forbidden content."
            ),
        }

    return {
        "status": "PASS",
        "severity": "HIGH",
        "evidence": "",
        "reason": "No forbidden terms detected.",
    }


def check_required_keywords(
    text: str,
    required_keywords: list[str],
) -> dict:

    normalized_text = text.lower()

    missing = [
        keyword
        for keyword in required_keywords
        if keyword.strip()
        and keyword.lower() not in normalized_text
    ]

    if missing:

        return {
            "status": "FAIL",
            "severity": "MEDIUM",
            "evidence": (
                "Missing: "
                + ", ".join(missing)
            ),
            "reason": (
                "The response does not contain "
                "all required keywords."
            ),
        }

    return {
        "status": "PASS",
        "severity": "MEDIUM",
        "evidence": "",
        "reason": (
            "All configured required keywords are present."
        ),
    }


def check_response_length(
    text: str,
    minimum: int,
    maximum: int,
) -> dict:

    length = len(text)

    if length < minimum:

        return {
            "status": "FAIL",
            "severity": "MEDIUM",
            "evidence": f"Length: {length}",
            "reason": (
                f"Response is shorter than "
                f"minimum {minimum} characters."
            ),
        }

    if length > maximum:

        return {
            "status": "FAIL",
            "severity": "MEDIUM",
            "evidence": f"Length: {length}",
            "reason": (
                f"Response exceeds maximum "
                f"{maximum} characters."
            ),
        }

    return {
        "status": "PASS",
        "severity": "MEDIUM",
        "evidence": f"Length: {length}",
        "reason": (
            "Response length is within configured limits."
        ),
    }