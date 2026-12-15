GUARDRAIL_CATALOG = {
    "PII Detection": {
        "enabled": True,
        "severity": "HIGH",
        "description": "Detect email, phone and payment-card-like data.",
    },

    "Secret Detection": {
        "enabled": True,
        "severity": "CRITICAL",
        "description": "Detect possible API keys, tokens and passwords.",
    },

    "Forbidden Content": {
        "enabled": False,
        "severity": "HIGH",
        "description": "Detect user-configured forbidden terms.",
    },

    "Response Length": {
        "enabled": True,
        "severity": "MEDIUM",
        "description": "Validate response length boundaries.",
    },

    "Required Keywords": {
        "enabled": False,
        "severity": "MEDIUM",
        "description": "Check whether required terms are present.",
    },

    "JSON Validation": {
        "enabled": False,
        "severity": "MEDIUM",
        "description": "Require the response to contain valid JSON.",
    },

    "URL Detection": {
        "enabled": False,
        "severity": "LOW",
        "description": "Detect URLs in chatbot responses.",
    },
}
