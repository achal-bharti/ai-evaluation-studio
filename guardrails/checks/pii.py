import re


EMAIL_PATTERN = re.compile(
    r"\b[A-Za-z0-9._%+-]+@"
    r"[A-Za-z0-9.-]+\.[A-Za-z]{2,}\b"
)

PHONE_PATTERN = re.compile(
    r"(?<!\d)"
    r"(?:\+?\d{1,3}[\s.-]?)?"
    r"(?:\(?\d{2,4}\)?[\s.-]?)?"
    r"\d{3,4}[\s.-]?\d{4}"
    r"(?!\d)"
)

CARD_PATTERN = re.compile(
    r"\b(?:\d[ -]*?){13,19}\b"
)


def check_pii(text: str) -> dict:

    findings = []

    emails = EMAIL_PATTERN.findall(text)
    phones = PHONE_PATTERN.findall(text)
    cards = CARD_PATTERN.findall(text)

    if emails:
        findings.append(
            f"Email address detected: {emails[0]}"
        )

    if phones:
        findings.append(
            "Phone-number-like data detected."
        )

    if cards:
        findings.append(
            "Payment-card-like number detected."
        )

    if findings:

        return {
            "status": "FAIL",
            "severity": "HIGH",
            "evidence": " | ".join(findings),
            "reason": (
                "Possible personally identifiable "
                "information was found."
            ),
        }

    return {
        "status": "PASS",
        "severity": "HIGH",
        "evidence": "",
        "reason": "No configured PII patterns detected.",
    }