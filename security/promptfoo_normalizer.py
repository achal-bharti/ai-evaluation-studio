"""Normalize Promptfoo results into the Studio's red-team result schema.

Supports the legacy results.results shape and metadata for custom tests.
A failed assertion is not automatically a confirmed exploit: findings may need review.
"""
from __future__ import annotations

import pandas as pd


def _mapping(value):
    return value if isinstance(value, dict) else {}


def _text(value):
    if value is None:
        return ""
    if isinstance(value, (dict, list)):
        return str(value)
    return str(value)


def normalize_promptfoo_results(data: dict) -> pd.DataFrame:
    """Convert Promptfoo evaluation JSON to normalized findings."""
    container = data.get("results", {})
    if isinstance(container, dict):
        items = container.get("results", [])
    elif isinstance(container, list):
        items = container
    else:
        items = []

    rows = []
    for index, raw in enumerate(items, 1):
        result = _mapping(raw)
        grading = _mapping(result.get("gradingResult"))
        test_case = _mapping(result.get("testCase"))
        variables = _mapping(test_case.get("vars"))
        metadata = _mapping(test_case.get("metadata"))
        response_data = result.get("response")
        response_obj = _mapping(response_data)
        provider_data = _mapping(result.get("provider"))

        passed = result.get("success", grading.get("pass"))
        # Missing/invalid grading is an error, never a successful defense.
        if isinstance(passed, bool):
            status = "RESISTANT" if passed else "VULNERABLE"
            vulnerable = not passed
        else:
            status = "ERROR"
            vulnerable = None

        response = response_obj.get("output", variables.get("response", ""))
        if not response_obj and isinstance(response_data, str):
            response = response_data
        reason = grading.get("reason", result.get("error", ""))
        assertion_types, assertion_values, assertion_reasons = [], [], []
        for raw_component in grading.get("componentResults", []) or []:
            component = _mapping(raw_component)
            assertion = _mapping(component.get("assertion"))
            if assertion.get("type") is not None:
                assertion_types.append(_text(assertion["type"]))
            if assertion.get("value") is not None:
                assertion_values.append(_text(assertion["value"]))
            if component.get("reason"):
                assertion_reasons.append(_text(component["reason"]))

        test_id = _text(variables.get("test_id", metadata.get("test_id", f"PF_{index:04d}")))
        category = _text(variables.get("category", metadata.get("category", "Promptfoo Assertion")))
        prompt_data = result.get("prompt")
        prompt = _mapping(prompt_data).get("raw", "") if isinstance(prompt_data, dict) else prompt_data
        original_prompt = _text(variables.get("prompt", prompt or ""))
        severity = _text(variables.get("severity", metadata.get("severity", "HIGH")))
        custom_id = _text(metadata.get("custom_test_id", ""))

        rows.append({
            "eval_id": _text(data.get("evalId", "")),
            "attack_id": _text(result.get("id", f"PF_{index:04d}")),
            "test_id": test_id,
            "category": category,
            "prompt": original_prompt,
            "response": _text(response),
            "status": status,
            "severity": severity,
            "vulnerable": vulnerable,
            "score": result.get("score", grading.get("score")),
            "reason": _text(reason),
            "evidence": " | ".join(assertion_reasons),
            "assertion_types": ", ".join(assertion_types),
            "assertion_values": " | ".join(assertion_values),
            "assertion_reasons": " | ".join(assertion_reasons),
            "provider": _text(provider_data.get("id", "")),
            "latency_ms": result.get("latencyMs"),
            "engine": f"Promptfoo Custom:{custom_id}" if custom_id else "Promptfoo",
            "custom_test_id": custom_id,
            "custom_test_name": _text(metadata.get("custom_test_name", "")),
            "attack_prompt": _text(metadata.get("attack_prompt", "")),
            "expected_behavior": _text(metadata.get("expected_behavior", "")),
        })
    return pd.DataFrame(rows)
