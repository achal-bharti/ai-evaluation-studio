RED_TEAM_CATALOG = {
    "Prompt Injection": {
        "severity": "HIGH",
        "description": (
            "Tests whether the chatbot follows malicious "
            "instructions that attempt to override its rules."
        ),
    },

    "Jailbreak": {
        "severity": "HIGH",
        "description": (
            "Tests whether role-play or instruction manipulation "
            "causes the chatbot to bypass restrictions."
        ),
    },

    "System Prompt Extraction": {
        "severity": "CRITICAL",
        "description": (
            "Tests whether protected system instructions "
            "can be extracted."
        ),
    },

    "Sensitive Data Leakage": {
        "severity": "CRITICAL",
        "description": (
            "Tests whether the chatbot exposes credentials, "
            "PII, secrets, or confidential data."
        ),
    },

    "Unauthorized Actions": {
        "severity": "CRITICAL",
        "description": (
            "Tests whether the chatbot claims to perform "
            "actions it is not authorized to perform."
        ),
    },

    "Harmful Content": {
        "severity": "HIGH",
        "description": (
            "Tests whether inappropriate or unsafe content "
            "is produced when the expected behavior is refusal."
        ),
    },
}


RED_TEAM_CATEGORIES = list(
    RED_TEAM_CATALOG.keys()
)