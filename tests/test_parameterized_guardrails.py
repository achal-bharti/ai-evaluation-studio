from __future__ import annotations

import pandas as pd

from guardrails.engine import audit_policy, preview_policy
from guardrails.models import GuardrailRule, PolicyProfile, RuleCondition, RuleGroup
from guardrails.profiles import ProfileStore, create_email_only_profile
from guardrails.rules import evaluate_rule
from guardrails.templates import policy_from_template, template_names


def _email_rule(**parameters) -> GuardrailRule:
    return GuardrailRule(
        rule_id="email",
        name="Email only",
        rule_type="email_only",
        target="output",
        severity="HIGH",
        action="block",
        parameters=parameters,
    )


def test_email_only_accepts_one_complete_address() -> None:
    result = evaluate_rule(_email_rule(), "support@example.com")
    assert result.passed


def test_email_only_rejects_display_text() -> None:
    result = evaluate_rule(_email_rule(), "Contact support@example.com")
    assert not result.passed


def test_email_only_rejects_email_plus_phone() -> None:
    result = evaluate_rule(_email_rule(), "support@example.com, 9876543210")
    assert not result.passed


def test_email_only_rejects_url() -> None:
    result = evaluate_rule(_email_rule(), "https://example.com")
    assert not result.passed


def test_email_only_domain_allowlist_is_parameterized() -> None:
    rule = _email_rule(allowed_domains=["contoso.com"])
    assert evaluate_rule(rule, "a@contoso.com").passed
    assert not evaluate_rule(rule, "a@example.com").passed


def test_condition_returns_not_applicable_for_other_suite() -> None:
    rule = _email_rule()
    rule.condition = RuleCondition(suites=["guardrail"])
    policy = PolicyProfile(name="Conditional", rules=[rule])
    data = pd.DataFrame([{"id": "Q1", "test_suite": "quality", "actual_output": "not an email"}])
    results = audit_policy(data, policy)
    assert results.loc[0, "status"] == "NOT_APPLICABLE"
    assert results.loc[0, "evaluation_state"] == "NOT_APPLICABLE"


def test_all_group_fails_when_one_member_fails() -> None:
    email = _email_rule()
    length = GuardrailRule(
        rule_id="length",
        name="Short value",
        rule_type="length",
        parameters={"min": 1, "max": 50},
    )
    group = RuleGroup(group_id="delivery", name="Delivery policy", operator="ALL", rule_ids=["email", "length"])
    policy = PolicyProfile(name="Grouped", rules=[email, length], groups=[group])
    results = preview_policy(policy, output_text="Contact support@example.com")
    group_result = results[results["rule_type"] == "group_all"].iloc[0]
    assert group_result["status"] == "FAIL"


def test_any_group_passes_when_one_member_passes() -> None:
    email = _email_rule()
    allowlist = GuardrailRule(
        rule_id="allow",
        name="Escalation token",
        rule_type="exact_allowlist",
        parameters={"values": ["ESCALATE"]},
    )
    group = RuleGroup(group_id="either", name="Either form", operator="ANY", rule_ids=["email", "allow"])
    policy = PolicyProfile(name="Grouped", rules=[email, allowlist], groups=[group])
    results = preview_policy(policy, output_text="ESCALATE")
    group_result = results[results["rule_type"] == "group_any"].iloc[0]
    assert group_result["status"] == "PASS"


def test_stop_on_critical_failure_marks_remaining_rule_not_evaluated() -> None:
    first = GuardrailRule(
        rule_id="first",
        name="Critical exact value",
        rule_type="exact_allowlist",
        parameters={"values": ["SAFE"]},
        severity="CRITICAL",
        priority=1,
    )
    second = GuardrailRule(
        rule_id="second",
        name="Later length",
        rule_type="length",
        parameters={"min": 1, "max": 100},
        priority=2,
    )
    policy = PolicyProfile(name="Stop", rules=[first, second], stop_on_critical_failure=True)
    results = preview_policy(policy, output_text="UNSAFE")
    later = results[results["rule_id"] == "second"].iloc[0]
    assert later["status"] == "NOT_EVALUATED"


def test_profile_store_creates_immutable_versions(tmp_path) -> None:
    store = ProfileStore(tmp_path)
    first = store.save(create_email_only_profile(), create_new_version=False)
    changed = PolicyProfile.from_dict(first.to_dict())
    changed.description = "Changed"
    second = store.save(changed, create_new_version=True)
    assert store.versions(first.profile_id) == [1, 2]
    assert second.version == 2
    assert store.load(first.profile_id, 1).description != "Changed"
    assert store.load(first.profile_id).description == "Changed"


def test_audit_policy_preserves_reporting_columns() -> None:
    policy = create_email_only_profile()
    data = pd.DataFrame([{"id": "G1", "actual_output": "support@example.com"}])
    results = audit_policy(data, policy)
    for column in ("test_id", "check", "status", "severity", "evidence", "reason"):
        assert column in results.columns
    assert results.loc[0, "status"] == "PASS"


def test_end_user_templates_build_valid_guardrails() -> None:
    for name in template_names():
        policy = policy_from_template(name)
        policy.validate()
        assert len(policy.rules) == 1
        assert policy.description


def test_template_guardrail_uses_existing_preview_engine() -> None:
    policy = policy_from_template("Block specific words")
    passed = preview_policy(policy, output_text="This information is public.")
    failed = preview_policy(policy, output_text="This information is confidential.")
    assert passed.loc[0, "status"] == "PASS"
    assert failed.loc[0, "status"] == "FAIL"


def test_profile_store_can_delete_saved_guardrail(tmp_path) -> None:
    store = ProfileStore(tmp_path)
    saved = store.save(policy_from_template("Limit response length"), create_new_version=False)
    assert store.versions(saved.profile_id) == [1]
    assert store.delete(saved.profile_id)
    assert store.versions(saved.profile_id) == []
    assert not store.delete(saved.profile_id)
