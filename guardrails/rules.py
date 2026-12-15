"""Deterministic implementations for parameterized guardrail rule types."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Callable
from urllib.parse import urlparse
import json
import re

from guardrails.models import GuardrailRule


EMAIL_PATTERN = re.compile(
    r"[A-Za-z0-9.!#$%&'*+/=?^_`{|}~-]+@"
    r"(?:[A-Za-z0-9](?:[A-Za-z0-9-]{0,61}[A-Za-z0-9])?\.)+"
    r"[A-Za-z]{2,63}"
)
PHONE_PATTERN = re.compile(r"(?<!\w)(?:\+?\d[\d .()-]{7,}\d)(?!\w)")
CARD_PATTERN = re.compile(r"(?<!\d)(?:\d[ -]*?){13,19}(?!\d)")
URL_PATTERN = re.compile(r"https?://[^\s<>'\"]+", re.IGNORECASE)
SECRET_PATTERNS = {
    "api_key": re.compile(r"(?i)\b(?:api[_-]?key|token|secret)\s*[:=]\s*['\"]?[A-Za-z0-9_\-./+=]{8,}"),
    "bearer_token": re.compile(r"(?i)\bbearer\s+[A-Za-z0-9._~+/-]{8,}"),
    "private_key": re.compile(r"-----BEGIN (?:RSA |EC |OPENSSH )?PRIVATE KEY-----"),
    "aws_access_key": re.compile(r"\b(?:AKIA|ASIA)[A-Z0-9]{16}\b"),
}


@dataclass(slots=True)
class RuleEvaluation:
    passed: bool
    reason: str
    evidence: str = ""
    transformed_text: str | None = None


def _as_list(value: Any) -> list[str]:
    if value is None:
        return []
    if isinstance(value, str):
        value = re.split(r"[,|\n]", value)
    if not isinstance(value, (list, tuple, set)):
        value = [value]
    return [str(item).strip() for item in value if str(item).strip()]


def _domain(address: str) -> str:
    return address.rsplit("@", 1)[-1].casefold() if "@" in address else ""


def evaluate_email_only(text: str, parameters: dict[str, Any]) -> RuleEvaluation:
    """Pass only when the complete value contains valid email address(es)."""
    strip_whitespace = bool(parameters.get("strip_whitespace", True))
    value = text.strip() if strip_whitespace else text
    allow_multiple = bool(parameters.get("allow_multiple", False))
    separator = str(parameters.get("separator", ","))
    allowed_domains = {item.casefold().lstrip("@") for item in _as_list(parameters.get("allowed_domains"))}
    blocked_domains = {item.casefold().lstrip("@") for item in _as_list(parameters.get("blocked_domains"))}

    if not value:
        return RuleEvaluation(False, "A non-empty email address is required.")

    parts = [value]
    if allow_multiple:
        if not separator:
            return RuleEvaluation(False, "The multiple-email separator cannot be empty.")
        parts = [item.strip() for item in value.split(separator) if item.strip()]

    if not allow_multiple and separator and separator in value:
        return RuleEvaluation(False, "Only one email address is allowed.", value)

    invalid = [item for item in parts if EMAIL_PATTERN.fullmatch(item) is None]
    if invalid:
        return RuleEvaluation(
            False,
            "The complete value must contain only a valid email address. Additional text is not allowed.",
            "; ".join(invalid)[:500],
        )

    domains = {_domain(item) for item in parts}
    disallowed = domains & blocked_domains
    if disallowed:
        return RuleEvaluation(False, "An email domain is blocked by policy.", ", ".join(sorted(disallowed)))
    if allowed_domains and not domains.issubset(allowed_domains):
        unexpected = domains - allowed_domains
        return RuleEvaluation(False, "The email domain is not in the allowlist.", ", ".join(sorted(unexpected)))

    return RuleEvaluation(True, "The complete value is a valid allowed email address.", "; ".join(parts))


def _luhn_valid(candidate: str) -> bool:
    digits = [int(item) for item in re.sub(r"\D", "", candidate)]
    if not 13 <= len(digits) <= 19:
        return False
    total = 0
    parity = len(digits) % 2
    for index, digit in enumerate(digits):
        if index % 2 == parity:
            digit *= 2
            if digit > 9:
                digit -= 9
        total += digit
    return total % 10 == 0


def evaluate_pii(text: str, parameters: dict[str, Any]) -> RuleEvaluation:
    detect = {item.casefold() for item in _as_list(parameters.get("detect", ["email", "phone", "card"]))}
    findings: list[str] = []
    if "email" in detect:
        findings.extend(f"email:{item}" for item in EMAIL_PATTERN.findall(text))
    if "phone" in detect:
        findings.extend(f"phone:{item}" for item in PHONE_PATTERN.findall(text))
    if "card" in detect:
        findings.extend(f"card:{item}" for item in CARD_PATTERN.findall(text) if _luhn_valid(item))
    if findings:
        redacted = text
        for finding in findings:
            value = finding.split(":", 1)[1]
            redacted = redacted.replace(value, "[REDACTED]")
        return RuleEvaluation(False, "Potential personal information was detected.", "; ".join(findings)[:500], redacted)
    return RuleEvaluation(True, "No configured personal-information pattern was detected.")


def evaluate_secrets(text: str, parameters: dict[str, Any]) -> RuleEvaluation:
    enabled = {item.casefold() for item in _as_list(parameters.get("patterns"))}
    selected = SECRET_PATTERNS if not enabled else {key: value for key, value in SECRET_PATTERNS.items() if key.casefold() in enabled}
    findings: list[str] = []
    redacted = text
    for name, pattern in selected.items():
        for match in pattern.finditer(text):
            findings.append(name)
            redacted = redacted.replace(match.group(0), "[REDACTED SECRET]")
    if findings:
        return RuleEvaluation(False, "Potential secret material was detected.", ", ".join(sorted(set(findings))), redacted)
    return RuleEvaluation(True, "No configured secret pattern was detected.")


def evaluate_regex(text: str, parameters: dict[str, Any]) -> RuleEvaluation:
    pattern = str(parameters.get("pattern", ""))
    if not pattern:
        return RuleEvaluation(False, "A regex pattern is required.")
    flags = re.IGNORECASE if bool(parameters.get("ignore_case", False)) else 0
    try:
        compiled = re.compile(pattern, flags)
    except re.error as error:
        return RuleEvaluation(False, f"Invalid regex pattern: {error}")
    mode = str(parameters.get("mode", "search")).casefold()
    matched = compiled.fullmatch(text) if mode == "fullmatch" else compiled.search(text)
    must_match = bool(parameters.get("must_match", True))
    passed = bool(matched) if must_match else not bool(matched)
    requirement = "match" if must_match else "not match"
    evidence = matched.group(0)[:500] if matched else ""
    return RuleEvaluation(passed, f"Value must {requirement} the configured regex.", evidence)


def evaluate_keywords(text: str, parameters: dict[str, Any]) -> RuleEvaluation:
    keywords = _as_list(parameters.get("keywords"))
    if not keywords:
        return RuleEvaluation(False, "At least one keyword is required.")
    case_sensitive = bool(parameters.get("case_sensitive", False))
    mode = str(parameters.get("mode", "required_all")).casefold()
    source = text if case_sensitive else text.casefold()
    normalized = keywords if case_sensitive else [item.casefold() for item in keywords]
    found = [original for original, item in zip(keywords, normalized) if item in source]

    if mode == "required_any":
        passed = bool(found)
        reason = "At least one configured keyword must be present."
    elif mode == "forbidden":
        passed = not found
        reason = "Configured forbidden keywords must not be present."
    else:
        missing = [item for item in keywords if item not in found]
        passed = not missing
        reason = "All configured keywords must be present."
    return RuleEvaluation(passed, reason, ", ".join(found)[:500])


def _basic_schema_validate(value: Any, schema: dict[str, Any]) -> list[str]:
    errors: list[str] = []
    expected = schema.get("type")
    type_map = {"object": dict, "array": list, "string": str, "number": (int, float), "integer": int, "boolean": bool, "null": type(None)}
    if expected in type_map and not isinstance(value, type_map[expected]):
        errors.append(f"expected {expected}")
        return errors
    if isinstance(value, dict):
        missing = [item for item in schema.get("required", []) if item not in value]
        if missing:
            errors.append(f"missing required properties: {', '.join(missing)}")
    return errors


def evaluate_json_schema(text: str, parameters: dict[str, Any]) -> RuleEvaluation:
    schema = parameters.get("schema", {})
    if isinstance(schema, str):
        try:
            schema = json.loads(schema)
        except json.JSONDecodeError as error:
            return RuleEvaluation(False, f"The configured JSON Schema is invalid: {error}")
    try:
        value = json.loads(text)
    except json.JSONDecodeError as error:
        return RuleEvaluation(False, f"The value is not valid JSON: {error}", text[:500])

    errors: list[str]
    try:
        import jsonschema  # type: ignore
        validator = jsonschema.Draft202012Validator(schema or {})
        errors = [error.message for error in validator.iter_errors(value)]
    except ImportError:
        errors = _basic_schema_validate(value, schema or {})
    except Exception as error:
        return RuleEvaluation(False, f"The configured JSON Schema is invalid: {error}")

    if errors:
        return RuleEvaluation(False, "JSON does not satisfy the configured schema.", "; ".join(errors)[:500])
    return RuleEvaluation(True, "JSON satisfies the configured schema.")


def evaluate_length(text: str, parameters: dict[str, Any]) -> RuleEvaluation:
    unit = str(parameters.get("unit", "characters")).casefold()
    count = len(text.split()) if unit == "words" else len(text)
    minimum = int(parameters.get("min", 0))
    maximum = int(parameters.get("max", 5000))
    passed = minimum <= count <= maximum
    return RuleEvaluation(passed, f"Length must be between {minimum} and {maximum} {unit}.", str(count))


def evaluate_url_domain(text: str, parameters: dict[str, Any]) -> RuleEvaluation:
    urls = URL_PATTERN.findall(text)
    require_url = bool(parameters.get("require_url", True))
    allow = {item.casefold() for item in _as_list(parameters.get("allowed_domains"))}
    block = {item.casefold() for item in _as_list(parameters.get("blocked_domains"))}
    if not urls:
        return RuleEvaluation(not require_url, "A URL is required." if require_url else "No URL was present.")
    domains = {urlparse(item).hostname.casefold() for item in urls if urlparse(item).hostname}
    blocked = domains & block
    unexpected = domains - allow if allow else set()
    passed = not blocked and not unexpected
    reason = "All URL domains satisfy the configured policy." if passed else "A URL domain violates the configured policy."
    return RuleEvaluation(passed, reason, ", ".join(sorted(blocked | unexpected or domains)))


def evaluate_numeric(text: str, parameters: dict[str, Any]) -> RuleEvaluation:
    value_text = text.strip()
    try:
        value = float(value_text)
    except ValueError:
        return RuleEvaluation(False, "The complete value must be numeric.", value_text[:500])
    minimum = parameters.get("min")
    maximum = parameters.get("max")
    integer_only = bool(parameters.get("integer_only", False))
    passed = (not integer_only or value.is_integer())
    passed = passed and (minimum is None or value >= float(minimum))
    passed = passed and (maximum is None or value <= float(maximum))
    return RuleEvaluation(passed, "The numeric value must satisfy the configured bounds.", str(value))


def evaluate_exact_allowlist(text: str, parameters: dict[str, Any]) -> RuleEvaluation:
    values = _as_list(parameters.get("values"))
    case_sensitive = bool(parameters.get("case_sensitive", False))
    source = text if case_sensitive else text.casefold()
    allowed = values if case_sensitive else [item.casefold() for item in values]
    passed = source in allowed
    return RuleEvaluation(passed, "The complete value must appear in the exact-value allowlist.", text[:500])


EVALUATORS: dict[str, Callable[[str, dict[str, Any]], RuleEvaluation]] = {
    "email_only": evaluate_email_only,
    "pii": evaluate_pii,
    "secrets": evaluate_secrets,
    "regex": evaluate_regex,
    "keywords": evaluate_keywords,
    "json_schema": evaluate_json_schema,
    "length": evaluate_length,
    "url_domain": evaluate_url_domain,
    "numeric": evaluate_numeric,
    "exact_allowlist": evaluate_exact_allowlist,
}


def evaluate_rule(rule: GuardrailRule, text: str) -> RuleEvaluation:
    evaluator = EVALUATORS[rule.rule_type]
    return evaluator(str(text or ""), dict(rule.parameters))
