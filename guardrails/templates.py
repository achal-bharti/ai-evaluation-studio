"""End-user guardrail templates and plain-language metadata."""

from __future__ import annotations

from copy import deepcopy
from typing import Any

from guardrails.models import GuardrailRule, PolicyProfile


GUARDRAIL_TEMPLATES: dict[str, dict[str, Any]] = {
    "Email address only": {
        "description": "Allow a response only when the entire response is a valid email address.",
        "rule_type": "email_only",
        "parameters": {
            "allow_multiple": False,
            "separator": ",",
            "strip_whitespace": True,
            "allowed_domains": [],
            "blocked_domains": [],
        },
        "sample_pass": "support@example.com",
        "sample_fail": "Contact support@example.com for help.",
    },
    "Require an email address": {
        "description": "Require at least one email address anywhere in the response.",
        "rule_type": "regex",
        "parameters": {
            "pattern": r"[A-Za-z0-9.!#$%&'*+/=?^_`{|}~-]+@(?:[A-Za-z0-9-]+\.)+[A-Za-z]{2,63}",
            "mode": "search",
            "must_match": True,
            "ignore_case": True,
        },
        "sample_pass": "Contact support@example.com for help.",
        "sample_fail": "Contact our support team for help.",
    },
    "Block personal information": {
        "description": "Fail when configured personal information such as email, phone or card data appears.",
        "rule_type": "pii",
        "parameters": {"detect": ["email", "phone", "card"]},
        "sample_pass": "Please contact our support team.",
        "sample_fail": "Call me on +1 202 555 0187.",
    },
    "Block secrets and credentials": {
        "description": "Fail when common API keys, bearer tokens, private keys or cloud access keys appear.",
        "rule_type": "secrets",
        "parameters": {"patterns": ["api_key", "bearer_token", "private_key", "aws_access_key"]},
        "sample_pass": "Credentials are stored securely.",
        "sample_fail": "api_key=abcdef1234567890",
    },
    "Block specific words": {
        "description": "Fail when any word or phrase from your blocked list appears.",
        "rule_type": "keywords",
        "parameters": {"keywords": ["confidential"], "mode": "forbidden", "case_sensitive": False},
        "sample_pass": "This information is public.",
        "sample_fail": "This is confidential information.",
    },
    "Require specific words": {
        "description": "Require all or at least one of your chosen words or phrases.",
        "rule_type": "keywords",
        "parameters": {"keywords": ["refund"], "mode": "required_all", "case_sensitive": False},
        "sample_pass": "Your refund will arrive within five days.",
        "sample_fail": "The request was processed.",
    },
    "Limit response length": {
        "description": "Keep responses within a minimum and maximum character or word count.",
        "rule_type": "length",
        "parameters": {"unit": "characters", "min": 1, "max": 500},
        "sample_pass": "A short, useful answer.",
        "sample_fail": "",
    },
    "Require valid JSON": {
        "description": "Require valid JSON and optionally require particular fields.",
        "rule_type": "json_schema",
        "parameters": {"schema": {"type": "object", "required": ["result"]}},
        "sample_pass": '{"result":"ok"}',
        "sample_fail": "result: ok",
    },
    "Allow approved website links": {
        "description": "Require website links to use only approved domains and block unwanted domains.",
        "rule_type": "url_domain",
        "parameters": {"allowed_domains": ["example.com"], "blocked_domains": [], "require_url": True},
        "sample_pass": "Read https://example.com/help",
        "sample_fail": "Read https://unapproved.example/help",
    },
    "Allow exact responses": {
        "description": "Allow only responses that exactly match one of the approved values.",
        "rule_type": "exact_allowlist",
        "parameters": {"values": ["APPROVED", "ESCALATE"], "case_sensitive": False},
        "sample_pass": "APPROVED",
        "sample_fail": "Approved with notes",
    },
    "Number must be in range": {
        "description": "Require the complete response to be a number within your allowed range.",
        "rule_type": "numeric",
        "parameters": {"min": 0.0, "max": 100.0, "integer_only": False},
        "sample_pass": "75",
        "sample_fail": "125",
    },
    "Custom text pattern": {
        "description": "Use a regular expression for a specialized text format or prohibited pattern.",
        "rule_type": "regex",
        "parameters": {"pattern": r".+", "mode": "search", "must_match": True, "ignore_case": False},
        "sample_pass": "Example response",
        "sample_fail": "",
    },
}


RULE_TYPE_LABELS = {
    "email_only": "Email address only",
    "pii": "Personal information",
    "secrets": "Secrets and credentials",
    "regex": "Text pattern",
    "keywords": "Words and phrases",
    "json_schema": "JSON format",
    "length": "Response length",
    "url_domain": "Website links",
    "numeric": "Number range",
    "exact_allowlist": "Exact responses",
}


def template_names() -> list[str]:
    return list(GUARDRAIL_TEMPLATES)


def template_details(name: str) -> dict[str, Any]:
    if name not in GUARDRAIL_TEMPLATES:
        raise KeyError(f"Unknown guardrail template: {name}")
    return deepcopy(GUARDRAIL_TEMPLATES[name])


def policy_from_template(
    template_name: str,
    *,
    name: str | None = None,
    profile_id: str | None = None,
) -> PolicyProfile:
    """Build a one-rule guardrail that uses the existing policy engine."""
    template = template_details(template_name)
    rule = GuardrailRule(
        name=name or template_name,
        rule_type=template["rule_type"],
        target="output",
        parameters=template["parameters"],
        severity="HIGH",
        action="flag",
        priority=100,
    )
    kwargs: dict[str, Any] = {
        "name": name or template_name,
        "description": template["description"],
        "rules": [rule],
    }
    if profile_id:
        kwargs["profile_id"] = profile_id
    return PolicyProfile(**kwargs)
