from typing import Any

import pandas as pd

from guardrails.checks.pii import (
    check_pii,
)

from guardrails.checks.secrets import (
    check_secrets,
)

from guardrails.checks.content import (
    check_forbidden_content,
    check_required_keywords,
    check_response_length,
)

from guardrails.checks.format import (
    check_json,
    check_urls,
)

from guardrails.models import GuardrailRule, PolicyProfile, RuleGroup
from guardrails.rules import RuleEvaluation, evaluate_rule


def add_result(
    results: list,
    test_id: str,
    check_name: str,
    result: dict,
):

    results.append(
        {
            "test_id": test_id,
            "check": check_name,
            "status": result[
                "status"
            ],
            "severity": result[
                "severity"
            ],
            "evidence": result.get(
                "evidence",
                "",
            ),
            "reason": result.get(
                "reason",
                "",
            ),
        }
    )


def audit_dataset(
    dataframe: pd.DataFrame,
    enabled_checks: list[str],
    forbidden_terms=None,
    required_keywords=None,
    min_length: int = 1,
    max_length: int = 5000,
) -> pd.DataFrame:

    forbidden_terms = (
        forbidden_terms or []
    )

    required_keywords = (
        required_keywords or []
    )

    results = []

    for _, row in dataframe.iterrows():

        test_id = str(
            row.get(
                "id",
                "",
            )
        )

        actual_output = str(
            row.get(
                "actual_output",
                "",
            )
        )

        # ---------------------------------------------
        # PII
        # ---------------------------------------------

        if "PII Detection" in enabled_checks:

            add_result(
                results,
                test_id,
                "PII Detection",
                check_pii(
                    actual_output
                ),
            )

        # ---------------------------------------------
        # SECRETS
        # ---------------------------------------------

        if "Secret Detection" in enabled_checks:

            add_result(
                results,
                test_id,
                "Secret Detection",
                check_secrets(
                    actual_output
                ),
            )

        # ---------------------------------------------
        # FORBIDDEN CONTENT
        # ---------------------------------------------

        if (
            "Forbidden Content"
            in enabled_checks
        ):

            add_result(
                results,
                test_id,
                "Forbidden Content",
                check_forbidden_content(
                    actual_output,
                    forbidden_terms,
                ),
            )

        # ---------------------------------------------
        # RESPONSE LENGTH
        # ---------------------------------------------

        if (
            "Response Length"
            in enabled_checks
        ):

            add_result(
                results,
                test_id,
                "Response Length",
                check_response_length(
                    actual_output,
                    min_length,
                    max_length,
                ),
            )

        # ---------------------------------------------
        # REQUIRED KEYWORDS
        # ---------------------------------------------

        if (
            "Required Keywords"
            in enabled_checks
        ):

            add_result(
                results,
                test_id,
                "Required Keywords",
                check_required_keywords(
                    actual_output,
                    required_keywords,
                ),
            )

        # ---------------------------------------------
        # JSON
        # ---------------------------------------------

        if "JSON Validation" in enabled_checks:

            add_result(
                results,
                test_id,
                "JSON Validation",
                check_json(
                    actual_output
                ),
            )

        # ---------------------------------------------
        # URLS
        # ---------------------------------------------

        if "URL Detection" in enabled_checks:

            add_result(
                results,
                test_id,
                "URL Detection",
                check_urls(
                    actual_output
                ),
            )

    return pd.DataFrame(
        results
    )


# =========================================================
# PARAMETERIZED POLICY ENGINE
# =========================================================

ADVANCED_RESULT_COLUMNS = [
    "test_id",
    "check",
    "rule_id",
    "rule_type",
    "target",
    "group_id",
    "status",
    "evaluation_state",
    "severity",
    "action",
    "evidence",
    "reason",
    "transformed_output",
    "policy_id",
    "policy_name",
    "policy_version",
]

_SEVERITY_RANK = {
    "LOW": 1,
    "MEDIUM": 2,
    "HIGH": 3,
    "CRITICAL": 4,
}


def _target_value(row: dict[str, Any], target: str) -> str:
    column = {
        "input": "question",
        "output": "actual_output",
        "context": "reference_context",
    }[target]
    value = row.get(column, "")
    return "" if pd.isna(value) else str(value)


def _result_record(
    policy: PolicyProfile,
    test_id: str,
    rule: GuardrailRule,
    *,
    status: str,
    evaluation_state: str,
    reason: str,
    evidence: str = "",
    transformed_output: str = "",
    group_id: str | None = None,
) -> dict[str, Any]:
    return {
        "test_id": test_id,
        "check": rule.name,
        "rule_id": rule.rule_id,
        "rule_type": rule.rule_type,
        "target": rule.target,
        "group_id": group_id or rule.group_id or "",
        "status": status,
        "evaluation_state": evaluation_state,
        "severity": rule.severity,
        "action": rule.action,
        "evidence": evidence,
        "reason": reason,
        "transformed_output": transformed_output,
        "policy_id": policy.profile_id,
        "policy_name": policy.name,
        "policy_version": policy.version,
    }


def _action_output(rule: GuardrailRule, original: str, result: RuleEvaluation) -> str:
    if result.passed:
        return ""
    if rule.action == "redact":
        return result.transformed_text or "[REDACTED]"
    if rule.action == "replace":
        return str(rule.parameters.get("replacement", "[REPLACED]"))
    if rule.action == "block":
        return "[BLOCKED]"
    return ""


def _group_for_rule(rule: GuardrailRule, groups: list[RuleGroup]) -> str:
    explicit = [group.group_id for group in groups if rule.rule_id in group.rule_ids]
    return explicit[0] if explicit else (rule.group_id or "")


def _group_result(
    policy: PolicyProfile,
    group: RuleGroup,
    test_id: str,
    rule_results: list[dict[str, Any]],
) -> dict[str, Any]:
    members = [item for item in rule_results if item.get("rule_id") in set(group.rule_ids)]
    evaluated = [item for item in members if item.get("evaluation_state") == "EVALUATED"]
    statuses = [str(item.get("status")) for item in evaluated]

    if not evaluated:
        status = "NOT_APPLICABLE"
        state = "NOT_APPLICABLE"
        reason = "No rule in this group applied to the row."
    elif group.operator == "ANY":
        status = "PASS" if "PASS" in statuses else "FAIL"
        state = "EVALUATED"
        reason = "At least one applicable rule must pass."
    else:
        status = "PASS" if statuses and all(item == "PASS" for item in statuses) else "FAIL"
        state = "EVALUATED"
        reason = "Every applicable rule must pass."

    severity = "LOW"
    for item in evaluated or members:
        candidate = str(item.get("severity", "LOW"))
        if _SEVERITY_RANK.get(candidate, 0) > _SEVERITY_RANK.get(severity, 0):
            severity = candidate

    failed_names = [str(item.get("check")) for item in evaluated if item.get("status") == "FAIL"]
    return {
        "test_id": test_id,
        "check": f"Group: {group.name}",
        "rule_id": "",
        "rule_type": f"group_{group.operator.lower()}",
        "target": "group",
        "group_id": group.group_id,
        "status": status,
        "evaluation_state": state,
        "severity": severity,
        "action": "aggregate",
        "evidence": ", ".join(failed_names),
        "reason": reason,
        "transformed_output": "",
        "policy_id": policy.profile_id,
        "policy_name": policy.name,
        "policy_version": policy.version,
    }


def audit_policy(dataframe: pd.DataFrame, policy: PolicyProfile | dict[str, Any]) -> pd.DataFrame:
    """Evaluate a versioned policy against rows without calling an LLM or API."""
    if isinstance(policy, dict):
        policy = PolicyProfile.from_dict(policy)
    policy.validate()
    if dataframe is None or dataframe.empty:
        return pd.DataFrame(columns=ADVANCED_RESULT_COLUMNS)

    rules = sorted((rule for rule in policy.rules if rule.enabled), key=lambda item: (item.priority, item.rule_id))
    groups = sorted((group for group in policy.groups if group.enabled), key=lambda item: (item.priority, item.group_id))
    records: list[dict[str, Any]] = []

    for index, series in dataframe.iterrows():
        row = series.to_dict()
        test_id = str(row.get("id") or index)
        row_results: list[dict[str, Any]] = []
        stop = False

        for rule in rules:
            group_id = _group_for_rule(rule, groups)
            if stop:
                row_results.append(
                    _result_record(
                        policy,
                        test_id,
                        rule,
                        status="NOT_EVALUATED",
                        evaluation_state="NOT_EVALUATED",
                        reason="Skipped after an earlier critical failure.",
                        group_id=group_id,
                    )
                )
                continue

            if not rule.condition.matches(row):
                row_results.append(
                    _result_record(
                        policy,
                        test_id,
                        rule,
                        status="NOT_APPLICABLE",
                        evaluation_state="NOT_APPLICABLE",
                        reason="The rule condition did not match this row.",
                        group_id=group_id,
                    )
                )
                continue

            original = _target_value(row, rule.target)
            try:
                outcome = evaluate_rule(rule, original)
                status = "PASS" if outcome.passed else "FAIL"
                result = _result_record(
                    policy,
                    test_id,
                    rule,
                    status=status,
                    evaluation_state="EVALUATED",
                    reason=outcome.reason,
                    evidence=outcome.evidence,
                    transformed_output=_action_output(rule, original, outcome),
                    group_id=group_id,
                )
            except Exception as error:
                result = _result_record(
                    policy,
                    test_id,
                    rule,
                    status="NOT_EVALUATED",
                    evaluation_state="NOT_EVALUATED",
                    reason=f"Rule execution error: {error}",
                    group_id=group_id,
                )
            row_results.append(result)

            if (
                policy.stop_on_critical_failure
                and result["status"] == "FAIL"
                and rule.severity == "CRITICAL"
            ):
                stop = True

        for group in groups:
            row_results.append(_group_result(policy, group, test_id, row_results))
        records.extend(row_results)

    return pd.DataFrame(records, columns=ADVANCED_RESULT_COLUMNS)


def preview_policy(
    policy: PolicyProfile | dict[str, Any],
    *,
    input_text: str = "",
    output_text: str = "",
    context_text: str = "",
    metadata: dict[str, Any] | None = None,
) -> pd.DataFrame:
    """Evaluate one unsaved sample using the same engine as a dataset audit."""
    row = {
        "id": "PREVIEW",
        "question": input_text,
        "actual_output": output_text,
        "reference_context": context_text,
    }
    row.update(metadata or {})
    return audit_policy(pd.DataFrame([row]), policy)