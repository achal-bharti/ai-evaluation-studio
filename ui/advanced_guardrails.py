"""Simple, end-user Guardrails workspace backed by the existing policy engine."""

from __future__ import annotations

from copy import deepcopy
from typing import Any
import json
import re
import uuid

import pandas as pd
import streamlit as st

from core.run_store import RunStore
from guardrails.engine import audit_policy, preview_policy
from guardrails.models import GuardrailRule, PolicyProfile, RuleCondition
from guardrails.profiles import ProfileStore
from guardrails.templates import (
    GUARDRAIL_TEMPLATES,
    RULE_TYPE_LABELS,
    policy_from_template,
    template_details,
    template_names,
)
from ui.state import selected_dataset
from ui.components import status_table


DRAFT_KEY = "guardrail_builder_draft"
EDITING_KEY = "guardrail_builder_editing_id"
TEMPLATE_KEY = "guardrail_builder_template"
TOKEN_KEY = "guardrail_builder_token"
PREVIEW_KEY = "guardrail_preview_results"
WORKSPACE_KEY = "guardrail_workspace_section"


GUARDRAIL_CATEGORY_LABELS = {
    "email_only": "Validation",
    "pii": "Privacy",
    "secrets": "Security",
    "keywords": "Content policy",
    "length": "Response quality",
    "json_schema": "Structure",
    "url_domain": "Web safety",
    "exact_allowlist": "Validation",
    "numeric": "Validation",
    "regex": "Custom pattern",
}


def _template_category(template_name: str) -> str:
    """Return a stable, end-user category for an existing engine template."""
    template = GUARDRAIL_TEMPLATES.get(template_name, {})
    rule_type = str(template.get("rule_type", "regex"))
    return GUARDRAIL_CATEGORY_LABELS.get(rule_type, "Other")


def _template_rule_label(template_name: str) -> str:
    template = GUARDRAIL_TEMPLATES.get(template_name, {})
    rule_type = str(template.get("rule_type", "regex"))
    return RULE_TYPE_LABELS.get(rule_type, rule_type.replace("_", " ").title())


FLASH_KEY = "guardrail_library_flash"


def _flash(message: str) -> None:
    """Keep a short confirmation across the page reload that follows a change."""
    st.session_state[FLASH_KEY] = message


def _queue_workspace(section: str) -> None:
    """Switch radio sections safely on the next Streamlit rerun."""
    st.session_state["guardrail_workspace_pending"] = section


def _csv_list(value: str) -> list[str]:
    return [item.strip() for item in re.split(r"[,|\n]", value or "") if item.strip()]


def _store() -> ProfileStore:
    return ProfileStore()


def _dataset() -> pd.DataFrame:
    dataframe = selected_dataset()
    if dataframe is None or dataframe.empty:
        return pd.DataFrame()
    if "test_suite" not in dataframe.columns:
        return dataframe.copy()
    suite = dataframe["test_suite"].fillna("").astype(str).str.strip().str.casefold()
    return dataframe[suite.eq("guardrail")].copy()


def _new_profile_id(name: str) -> str:
    slug = re.sub(r"[^a-z0-9]+", "_", name.casefold()).strip("_")[:42] or "guardrail"
    return f"{slug}_{uuid.uuid4().hex[:8]}"


def _guess_template(policy: PolicyProfile) -> str:
    if not policy.rules:
        return template_names()[0]
    rule = policy.rules[0]
    for name, template in GUARDRAIL_TEMPLATES.items():
        if template["rule_type"] == rule.rule_type:
            if name == "Require an email address" and "@" not in str(rule.parameters.get("pattern", "")):
                continue
            return name
    return "Custom text pattern"


def _set_draft(
    policy: PolicyProfile,
    *,
    template_name: str | None = None,
    editing_id: str | None = None,
) -> None:
    st.session_state[DRAFT_KEY] = policy.to_dict()
    st.session_state[EDITING_KEY] = editing_id
    st.session_state[TEMPLATE_KEY] = template_name or _guess_template(policy)
    st.session_state["guardrail_template_pending"] = st.session_state[TEMPLATE_KEY]
    st.session_state[TOKEN_KEY] = uuid.uuid4().hex[:8]
    st.session_state.pop(PREVIEW_KEY, None)


def _draft() -> PolicyProfile:
    value = st.session_state.get(DRAFT_KEY)
    if value:
        try:
            return PolicyProfile.from_dict(value)
        except (TypeError, ValueError):
            pass
    name = template_names()[0]
    policy = policy_from_template(name)
    _set_draft(policy, template_name=name)
    return policy


def _replace_rule(policy: PolicyProfile, rule: GuardrailRule) -> PolicyProfile:
    value = policy.to_dict()
    value["rules"] = [rule.to_dict()]
    value["groups"] = []
    return PolicyProfile.from_dict(value)


def _rule_parameters(rule: GuardrailRule, token: str) -> dict[str, Any]:
    params = deepcopy(rule.parameters)
    kind = rule.rule_type

    if kind == "email_only":
        allow_multiple = st.checkbox(
            "Allow more than one email address",
            value=bool(params.get("allow_multiple", False)),
            key=f"gr_multi_{token}",
            help="When off, the complete response must be exactly one email address.",
        )
        separator = ","
        if allow_multiple:
            separator = st.text_input(
                "Separator between email addresses",
                value=str(params.get("separator", ",")),
                key=f"gr_separator_{token}",
            )
        c1, c2 = st.columns(2)
        allowed = c1.text_area(
            "Allowed email domains (optional)",
            value="\n".join(params.get("allowed_domains", [])),
            placeholder="contoso.com\nexample.com",
            key=f"gr_email_allow_{token}",
            help="Leave empty to allow any domain.",
        )
        blocked = c2.text_area(
            "Blocked email domains (optional)",
            value="\n".join(params.get("blocked_domains", [])),
            key=f"gr_email_block_{token}",
        )
        return {
            "allow_multiple": allow_multiple,
            "separator": separator,
            "strip_whitespace": True,
            "allowed_domains": _csv_list(allowed),
            "blocked_domains": _csv_list(blocked),
        }

    if kind == "pii":
        detect = st.multiselect(
            "Personal information to detect",
            ["email", "phone", "card"],
            default=params.get("detect", ["email", "phone", "card"]),
            format_func=lambda item: {"email": "Email addresses", "phone": "Phone numbers", "card": "Payment card numbers"}[item],
            key=f"gr_pii_{token}",
        )
        return {"detect": detect}

    if kind == "secrets":
        choices = ["api_key", "bearer_token", "private_key", "aws_access_key"]
        labels = {
            "api_key": "API keys and generic secrets",
            "bearer_token": "Bearer tokens",
            "private_key": "Private keys",
            "aws_access_key": "AWS access keys",
        }
        selected = st.multiselect(
            "Secret types to detect",
            choices,
            default=params.get("patterns") or choices,
            format_func=lambda item: labels[item],
            key=f"gr_secret_{token}",
        )
        return {"patterns": selected}

    if kind == "keywords":
        values = st.text_area(
            "Words or phrases",
            value="\n".join(params.get("keywords", [])),
            placeholder="One word or phrase per line",
            key=f"gr_words_{token}",
        )
        c1, c2 = st.columns(2)
        mode_labels = {
            "forbidden": "Block any listed word",
            "required_all": "Require every listed word",
            "required_any": "Require at least one listed word",
        }
        options = list(mode_labels)
        current = str(params.get("mode", "required_all"))
        mode = c1.selectbox(
            "How should the list be used?",
            options,
            index=options.index(current) if current in options else 0,
            format_func=lambda item: mode_labels[item],
            key=f"gr_word_mode_{token}",
        )
        case_sensitive = c2.checkbox(
            "Match uppercase and lowercase exactly",
            value=bool(params.get("case_sensitive", False)),
            key=f"gr_word_case_{token}",
        )
        return {"keywords": _csv_list(values), "mode": mode, "case_sensitive": case_sensitive}

    if kind == "length":
        c1, c2, c3 = st.columns(3)
        units = ["characters", "words"]
        current = str(params.get("unit", "characters"))
        unit = c1.selectbox(
            "Count by",
            units,
            index=units.index(current) if current in units else 0,
            key=f"gr_length_unit_{token}",
        )
        minimum = c2.number_input(
            "Minimum",
            min_value=0,
            value=int(params.get("min", 0)),
            key=f"gr_length_min_{token}",
        )
        maximum = c3.number_input(
            "Maximum",
            min_value=1,
            value=max(1, int(params.get("max", 500))),
            key=f"gr_length_max_{token}",
        )
        return {"unit": unit, "min": int(minimum), "max": int(maximum)}

    if kind == "json_schema":
        schema = params.get("schema", {"type": "object", "required": ["result"]})
        schema_text = st.text_area(
            "Expected JSON structure",
            value=json.dumps(schema, indent=2) if isinstance(schema, dict) else str(schema),
            height=150,
            key=f"gr_schema_{token}",
            help="Use JSON Schema. Example: require an object containing a result field.",
        )
        try:
            return {"schema": json.loads(schema_text)}
        except json.JSONDecodeError:
            st.warning("The JSON structure is not valid yet. Fix it before testing or saving.")
            return {"schema": schema_text}

    if kind == "url_domain":
        c1, c2 = st.columns(2)
        allowed = c1.text_area(
            "Allowed website domains",
            value="\n".join(params.get("allowed_domains", [])),
            placeholder="example.com",
            key=f"gr_url_allow_{token}",
        )
        blocked = c2.text_area(
            "Blocked website domains (optional)",
            value="\n".join(params.get("blocked_domains", [])),
            key=f"gr_url_block_{token}",
        )
        require_url = st.checkbox(
            "The response must include a website link",
            value=bool(params.get("require_url", True)),
            key=f"gr_url_required_{token}",
        )
        return {
            "allowed_domains": _csv_list(allowed),
            "blocked_domains": _csv_list(blocked),
            "require_url": require_url,
        }

    if kind == "exact_allowlist":
        values = st.text_area(
            "Allowed complete responses",
            value="\n".join(params.get("values", [])),
            placeholder="APPROVED\nESCALATE",
            key=f"gr_exact_{token}",
        )
        case_sensitive = st.checkbox(
            "Match uppercase and lowercase exactly",
            value=bool(params.get("case_sensitive", False)),
            key=f"gr_exact_case_{token}",
        )
        return {"values": _csv_list(values), "case_sensitive": case_sensitive}

    if kind == "numeric":
        c1, c2, c3 = st.columns(3)
        minimum = c1.number_input(
            "Minimum value",
            value=float(params.get("min", 0.0)),
            key=f"gr_num_min_{token}",
        )
        maximum = c2.number_input(
            "Maximum value",
            value=float(params.get("max", 100.0)),
            key=f"gr_num_max_{token}",
        )
        integer_only = c3.checkbox(
            "Whole numbers only",
            value=bool(params.get("integer_only", False)),
            key=f"gr_integer_{token}",
        )
        return {"min": minimum, "max": maximum, "integer_only": integer_only}

    pattern = st.text_area(
        "Text pattern (regular expression)",
        value=str(params.get("pattern", r".+")),
        key=f"gr_pattern_{token}",
        help="Use this advanced option for a specialized text format or prohibited pattern.",
    )
    c1, c2, c3 = st.columns(3)
    modes = ["search", "fullmatch"]
    current_mode = str(params.get("mode", "search"))
    mode = c1.selectbox(
        "Check",
        modes,
        index=modes.index(current_mode) if current_mode in modes else 0,
        format_func=lambda item: "Anywhere in the response" if item == "search" else "The complete response",
        key=f"gr_regex_mode_{token}",
    )
    must_match = c2.checkbox(
        "Pattern must appear",
        value=bool(params.get("must_match", True)),
        key=f"gr_must_match_{token}",
    )
    ignore_case = c3.checkbox(
        "Ignore uppercase/lowercase",
        value=bool(params.get("ignore_case", False)),
        key=f"gr_ignore_case_{token}",
    )
    return {"pattern": pattern, "mode": mode, "must_match": must_match, "ignore_case": ignore_case}


def _build_guardrail(policy: PolicyProfile, token: str) -> PolicyProfile:
    rule = policy.rules[0]
    c1, c2 = st.columns([2, 3])
    name = c1.text_input("Guardrail name", value=policy.name, key=f"gr_name_{token}")
    description = c2.text_input(
        "What this guardrail does",
        value=policy.description,
        key=f"gr_description_{token}",
    )

    st.markdown("#### Settings")
    parameters = _rule_parameters(rule, token)

    with st.expander("Advanced settings (optional)"):
        st.caption("The defaults are suitable for most users. Change these only when your test needs them.")
        a1, a2, a3, a4 = st.columns(4)
        target_options = ["output", "input", "context"]
        target_labels = {"output": "Chatbot response", "input": "User message", "context": "Reference context"}
        target = a1.selectbox(
            "Check this content",
            target_options,
            index=target_options.index(rule.target),
            format_func=lambda item: target_labels[item],
            key=f"gr_target_{token}",
        )
        severities = ["LOW", "MEDIUM", "HIGH", "CRITICAL"]
        severity = a2.selectbox(
            "Failure importance",
            severities,
            index=severities.index(rule.severity),
            format_func=str.title,
            key=f"gr_severity_{token}",
        )
        actions = ["flag", "block", "redact", "replace", "escalate"]
        action = a3.selectbox(
            "Recommended response",
            actions,
            index=actions.index(rule.action),
            format_func=str.title,
            key=f"gr_action_{token}",
            help="The Evaluation Studio reports this action; enforcement requires integration with your chatbot gateway.",
        )
        priority = a4.number_input(
            "Run order",
            min_value=0,
            value=int(rule.priority),
            step=10,
            key=f"gr_priority_{token}",
        )
        stop = st.checkbox(
            "Stop later checks after this guardrail has a critical failure",
            value=policy.stop_on_critical_failure,
            key=f"gr_stop_{token}",
        )
        st.markdown("**Run only for matching test cases (optional)**")
        d1, d2, d3 = st.columns(3)
        suites = d1.text_input(
            "Test suites",
            value=", ".join(rule.condition.suites),
            placeholder="guardrail",
            key=f"gr_condition_suite_{token}",
        )
        categories = d2.text_input(
            "Test categories",
            value=", ".join(rule.condition.categories),
            key=f"gr_condition_category_{token}",
        )
        tags = d3.text_input(
            "Any tag",
            value=", ".join(rule.condition.tags_any),
            key=f"gr_condition_tags_{token}",
        )

    updated_rule = GuardrailRule(
        rule_id=rule.rule_id,
        name=name.strip() or "Untitled guardrail",
        rule_type=rule.rule_type,
        target=target,
        parameters=parameters,
        severity=severity,
        action=action,
        condition=RuleCondition(
            suites=_csv_list(suites),
            categories=_csv_list(categories),
            tags_any=_csv_list(tags),
        ),
        priority=int(priority),
        enabled=rule.enabled,
    )
    value = policy.to_dict()
    value.update(
        {
            "name": name.strip() or "Untitled guardrail",
            "description": description.strip(),
            "stop_on_critical_failure": bool(stop),
            "rules": [updated_rule.to_dict()],
            "groups": [],
        }
    )
    return PolicyProfile.from_dict(value)


def _render_template_library() -> None:
    """Show engine-backed templates before exposing the detailed builder."""
    st.subheader("Ready-made guardrails")
    st.caption(
        "Start with a tested rule, then adjust only the settings your policy needs. "
        "Every template uses the existing local Guardrails engine."
    )

    search_col, category_col = st.columns([2, 1])
    search = search_col.text_input(
        "Search guardrails",
        placeholder="Search privacy, secrets, JSON, email...",
        key="guardrail_template_search",
    ).strip().casefold()
    categories = sorted({_template_category(name) for name in template_names()})
    category = category_col.selectbox(
        "Category",
        ["All categories"] + categories,
        key="guardrail_template_category",
    )

    visible: list[str] = []
    for name in template_names():
        details = template_details(name)
        searchable = " ".join(
            [
                name,
                str(details.get("description", "")),
                _template_category(name),
                _template_rule_label(name),
            ]
        ).casefold()
        if search and search not in searchable:
            continue
        if category != "All categories" and _template_category(name) != category:
            continue
        visible.append(name)

    st.caption(f"{len(visible)} of {len(template_names())} guardrails shown")
    if not visible:
        st.info("No guardrails match the current search and category filters.")
        return

    for start in range(0, len(visible), 3):
        columns = st.columns(3)
        for column, name in zip(columns, visible[start : start + 3]):
            details = template_details(name)
            with column:
                with st.container(border=True):
                    st.markdown(f"#### {name}")
                    st.caption(
                        f"{_template_category(name)} · {_template_rule_label(name)}"
                    )
                    st.write(details.get("description", "Reusable deterministic check."))
                    if st.button(
                        "Configure guardrail",
                        key=f"configure_template_{name}",
                        width="stretch",
                    ):
                        _set_draft(policy_from_template(name), template_name=name)
                        _queue_workspace("Guardrail Studio")
                        st.rerun()

    st.info(
        "Need a specialized text rule? Choose Build your own and select "
        "Custom text pattern."
    )


def _render_create() -> PolicyProfile:
    st.subheader("1. Create a guardrail")
    st.caption("Start from a ready-made template. Only the settings needed for that rule are shown.")

    policy = _draft()
    current_template = st.session_state.get(TEMPLATE_KEY, _guess_template(policy))
    names = template_names()
    if current_template not in names:
        current_template = names[0]
    pending_template = st.session_state.pop("guardrail_template_pending", None)
    if pending_template in names:
        st.session_state["guardrail_template_selector"] = pending_template
    template_widget: dict[str, Any] = {
        "key": "guardrail_template_selector",
    }
    if "guardrail_template_selector" not in st.session_state:
        template_widget["index"] = names.index(current_template)
    selected_template = st.selectbox(
        "Choose what you want to check",
        names,
        **template_widget,
    )
    if selected_template != current_template:
        _set_draft(policy_from_template(selected_template), template_name=selected_template)
        st.rerun()

    details = template_details(selected_template)
    st.info(details["description"])
    token = st.session_state.get(TOKEN_KEY, "draft")
    policy = _build_guardrail(policy, token)
    st.session_state[DRAFT_KEY] = policy.to_dict()
    return policy


def _render_test(policy: PolicyProfile) -> None:
    st.subheader("2. Test before saving")
    rule = policy.rules[0]
    template = template_details(st.session_state.get(TEMPLATE_KEY, _guess_template(policy)))
    target_labels = {"output": "chatbot response", "input": "user message", "context": "reference context"}
    sample = st.text_area(
        f"Sample {target_labels[rule.target]}",
        value=str(template.get("sample_pass", "")),
        height=110,
        key=f"guardrail_preview_sample_{st.session_state.get(TOKEN_KEY, 'draft')}",
    )

    if st.button("Test guardrail", type="primary", key="test_guardrail"):
        kwargs = {"input_text": "", "output_text": "", "context_text": ""}
        kwargs[{"input": "input_text", "output": "output_text", "context": "context_text"}[rule.target]] = sample
        st.session_state[PREVIEW_KEY] = preview_policy(
            policy,
            **kwargs,
            metadata={"test_suite": "guardrail"},
        )

    results = st.session_state.get(PREVIEW_KEY)
    if isinstance(results, pd.DataFrame) and not results.empty:
        row = results.iloc[0]
        if row.get("status") == "PASS":
            st.success(f"PASS — {row.get('reason', 'The sample follows this guardrail.')}")
        else:
            st.error(f"{row.get('status', 'FAIL')} — {row.get('reason', 'The sample did not follow this guardrail.')}")
        with st.expander("Test details"):
            columns = [column for column in ["check", "status", "severity", "evidence", "reason", "transformed_output"] if column in results.columns]
            st.dataframe(results[columns], hide_index=True, width="stretch")


def _validate_guardrail(policy: PolicyProfile) -> list[str]:
    errors: list[str] = []
    rule = policy.rules[0]
    if rule.rule_type == "keywords" and not rule.parameters.get("keywords"):
        errors.append("Add at least one word or phrase.")
    if rule.rule_type == "exact_allowlist" and not rule.parameters.get("values"):
        errors.append("Add at least one allowed response.")
    if rule.rule_type == "pii" and not rule.parameters.get("detect"):
        errors.append("Choose at least one type of personal information.")
    if rule.rule_type == "secrets" and not rule.parameters.get("patterns"):
        errors.append("Choose at least one secret type.")
    if rule.rule_type == "length" and int(rule.parameters.get("min", 0)) > int(rule.parameters.get("max", 0)):
        errors.append("Minimum length cannot be greater than maximum length.")
    if rule.rule_type == "numeric" and float(rule.parameters.get("min", 0)) > float(rule.parameters.get("max", 0)):
        errors.append("Minimum value cannot be greater than maximum value.")
    if rule.rule_type == "json_schema" and not isinstance(rule.parameters.get("schema"), dict):
        errors.append("Enter a valid JSON structure.")
    return errors


def _render_save(policy: PolicyProfile, store: ProfileStore) -> None:
    st.subheader("3. Save")
    editing_id = st.session_state.get(EDITING_KEY)
    errors = _validate_guardrail(policy)
    if errors:
        for error in errors:
            st.warning(error)

    c1, c2 = st.columns([2, 1])
    label = "Save changes" if editing_id else "Save guardrail"
    if c1.button(label, type="primary", width="stretch", disabled=bool(errors), key="save_guardrail"):
        value = policy.to_dict()
        if editing_id:
            value["profile_id"] = editing_id
        else:
            value["profile_id"] = _new_profile_id(policy.name)
            value["version"] = 1
        stored = store.save(PolicyProfile.from_dict(value), create_new_version=bool(editing_id))
        _set_draft(stored, template_name=_guess_template(stored), editing_id=stored.profile_id)
        _flash(f"Saved {stored.name} (version {stored.version}).")
        st.rerun()

    if c2.button("Start a new guardrail", width="stretch", key="new_guardrail"):
        first = template_names()[0]
        _set_draft(policy_from_template(first), template_name=first)
        st.rerun()


def _clone_guardrail(policy: PolicyProfile) -> PolicyProfile:
    value = policy.to_dict()
    value["profile_id"] = _new_profile_id(f"{policy.name} copy")
    value["name"] = f"{policy.name} (copy)"
    value["version"] = 1
    id_map: dict[str, str] = {}
    for rule in value["rules"]:
        old_id = rule["rule_id"]
        new_id = f"rule_{uuid.uuid4().hex[:10]}"
        id_map[old_id] = new_id
        rule["rule_id"] = new_id
    for group in value.get("groups", []):
        group["group_id"] = f"group_{uuid.uuid4().hex[:10]}"
        group["rule_ids"] = [id_map.get(item, item) for item in group.get("rule_ids", [])]
    return PolicyProfile.from_dict(value)


def _render_saved(store: ProfileStore) -> list[dict[str, Any]]:
    st.subheader("Saved guardrails")
    st.caption("Edit, duplicate, enable, export or remove reusable guardrails.")
    records = store.list_profiles()
    if not records:
        st.info("No guardrails have been saved yet.")
        return []

    labels = {f"{item['name']} · v{item['version']}": item["profile_id"] for item in records}
    selected_label = st.selectbox("Choose a saved guardrail", list(labels), key="saved_guardrail_selector")
    profile_id = labels[selected_label]
    policy = store.load(profile_id)
    enabled = any(rule.enabled for rule in policy.rules)
    status = "Enabled" if enabled else "Disabled"
    st.write(f"**{policy.name}** — {status}")
    st.caption(policy.description or "No description")
    if policy.rules:
        rule = policy.rules[0]
        st.caption(
            f"Checks: {RULE_TYPE_LABELS.get(rule.rule_type, rule.rule_type)} · "
            f"Target: {rule.target.title()} · Importance: {rule.severity.title()}"
        )

    edit_col, copy_col, toggle_col, export_col = st.columns(4)
    if edit_col.button("Edit", width="stretch", key="edit_saved_guardrail"):
        _set_draft(policy, template_name=_guess_template(policy), editing_id=profile_id)
        _queue_workspace("Guardrail Studio")
        st.rerun()
    if copy_col.button("Duplicate", width="stretch", key="duplicate_saved_guardrail"):
        duplicate = store.save(_clone_guardrail(policy), create_new_version=False)
        _flash(f"Created {duplicate.name}.")
        st.rerun()
    if toggle_col.button("Disable" if enabled else "Enable", width="stretch", key="toggle_saved_guardrail"):
        value = policy.to_dict()
        for rule in value["rules"]:
            rule["enabled"] = not enabled
        updated = store.save(PolicyProfile.from_dict(value), create_new_version=True)
        _flash(f"{updated.name} is now {'enabled' if not enabled else 'disabled'}.")
        st.rerun()
    export_col.download_button(
        "Download JSON",
        data=json.dumps(policy.to_dict(), indent=2),
        file_name=f"{policy.profile_id}_v{policy.version}.json",
        mime="application/json",
        width="stretch",
    )

    with st.expander("Delete this guardrail"):
        confirm = st.checkbox(
            f"I understand that every saved version of {policy.name} will be deleted.",
            key=f"delete_confirm_{profile_id}",
        )
        if st.button("Delete permanently", disabled=not confirm, key=f"delete_{profile_id}"):
            store.delete(profile_id)
            if st.session_state.get(EDITING_KEY) == profile_id:
                first = template_names()[0]
                _set_draft(policy_from_template(first), template_name=first)
            _flash(f"Deleted {policy.name}.")
            st.rerun()
    return records


def _render_results(results: pd.DataFrame) -> None:
    if results is None or results.empty:
        return
    st.divider()
    st.subheader("Review guardrail results")
    status = results.get("status", pd.Series(dtype=str))
    passed = int(status.eq("PASS").sum())
    failed = int(status.eq("FAIL").sum())
    skipped = int(status.isin(["NOT_APPLICABLE", "NOT_EVALUATED"]).sum())
    total = len(results)
    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Checks", total)
    c2.metric("Passed", passed)
    c3.metric("Failed", failed)
    c4.metric("Skipped", skipped)

    summary_tab, failures_tab, all_tab = st.tabs(["Summary", "Failures", "All results"])
    with summary_tab:
        if {"check", "status"}.issubset(results.columns):
            summary = results.groupby(["check", "status"], as_index=False).size().rename(columns={"size": "count"})
            st.dataframe(summary, hide_index=True, width="stretch")
            st.bar_chart(summary, x="check", y="count", color="status")
    with failures_tab:
        failures = results[status.eq("FAIL")].copy()
        if failures.empty:
            st.success("No guardrail failures were detected.")
        else:
            columns = [column for column in ["test_id", "check", "severity", "evidence", "reason", "action"] if column in failures.columns]
            st.dataframe(failures[columns], hide_index=True, width="stretch")
    with all_tab:
        status_table(results)


def _render_run(
    store: ProfileStore,
    records: list[dict[str, Any]],
    *,
    show_results: bool = True,
) -> None:
    st.divider()
    st.subheader("4. Run on selected test cases")
    dataframe = _dataset()
    full = selected_dataset()
    excluded = max(0, len(full) - len(dataframe)) if isinstance(full, pd.DataFrame) else 0

    enabled_policies: list[PolicyProfile] = []
    for record in records:
        policy = store.load(record["profile_id"])
        if any(rule.enabled for rule in policy.rules):
            enabled_policies.append(policy)

    label_to_id = {f"{item.name} · v{item.version}": item.profile_id for item in enabled_policies}
    selected_labels = st.multiselect(
        "Guardrails to run",
        list(label_to_id),
        default=list(label_to_id),
        key="guardrails_to_run",
        help="Disabled guardrails are not listed.",
    )
    c1, c2, c3 = st.columns(3)
    c1.metric("Guardrail test cases", len(dataframe))
    c2.metric("Guardrails", len(selected_labels))
    c3.metric("Planned checks", len(dataframe) * len(selected_labels))
    if excluded:
        st.caption(f"{excluded} selected quality or red-team case(s) are excluded from this run.")
    if dataframe.empty:
        st.info("Select guardrail rows on the Dataset page first. In a master dataset, use `test_suite = guardrail`.")
    if not enabled_policies:
        st.info("Save and enable at least one guardrail before running a dataset check.")

    if st.button(
        "Run guardrails",
        type="primary",
        width="stretch",
        disabled=dataframe.empty or not selected_labels,
        key="run_saved_guardrails",
    ):
        selected_ids = {label_to_id[label] for label in selected_labels}
        frames = [audit_policy(dataframe, policy) for policy in enabled_policies if policy.profile_id in selected_ids]
        results = pd.concat(frames, ignore_index=True) if frames else pd.DataFrame()
        st.session_state["guardrail_results"] = results
        run_id = st.session_state.get("current_run_id")
        if run_id:
            RunStore(run_id).save_guardrail_results(results)
            st.success(f"Guardrail run completed and was saved to run {run_id}.")
        else:
            st.success("Guardrail run completed in this session.")
            st.warning("Open or create an evaluation run to keep the results in run history.")

    results = st.session_state.get("guardrail_results")
    if show_results and isinstance(results, pd.DataFrame) and not results.empty:
        _render_results(results)


def render_advanced_guardrails() -> None:
    """Render the catalog-first Guardrails workspace over the existing engine."""
    st.caption(
        "Choose a ready-made policy check or build your own in Guardrail Studio. "
        "Guardrails run locally and do not use a judge model or API key."
    )
    st.markdown("**Choose → Configure → Test → Save → Run → Review**")
    store = _store()
    sections = [
        "Ready-made guardrails",
        "Guardrail Studio",
        "Saved & run",
        "Results",
    ]
    pending_section = st.session_state.pop("guardrail_workspace_pending", None)
    if pending_section in sections:
        st.session_state[WORKSPACE_KEY] = pending_section
    section = st.radio(
        "Guardrails workspace",
        sections,
        horizontal=True,
        key=WORKSPACE_KEY,
        label_visibility="collapsed",
    )
    st.divider()

    if section == "Ready-made guardrails":
        _render_template_library()
        return

    if section == "Guardrail Studio":
        st.subheader("Guardrail Studio")
        st.caption(
            "Configure one deterministic rule, preview it on a sample, and save it "
            "without changing the underlying policy engine."
        )
        policy = _render_create()
        _render_test(policy)
        _render_save(policy, store)
        return

    if section == "Saved & run":
        records = _render_saved(store)
        _render_run(store, records, show_results=False)
        return

    results = st.session_state.get("guardrail_results")
    if isinstance(results, pd.DataFrame) and not results.empty:
        _render_results(results)
    else:
        st.subheader("Guardrail results")
        st.info(
            "No guardrail results are available. Run one or more enabled guardrails "
            "from Saved & run, or open a previous evaluation run."
        )



# ---------------------------------------------------------------
# Guardrail Library (used by the Guardrails workspace steps)
# ---------------------------------------------------------------

LIBRARY_KEY = "guardrail_library_section"
LIBRARY_SECTIONS = ["Ready-made", "Build your own", "My guardrails"]

# Names used by the older screen map onto the three sections above,
# so every existing "Configure" and "Edit" button keeps working.
_LIBRARY_ALIASES = {
    "Ready-made guardrails": "Ready-made",
    "Guardrail Studio": "Build your own",
    "Saved & run": "My guardrails",
    "Results": "My guardrails",
}


def render_guardrail_library() -> None:
    """Ready-made, build-your-own and saved guardrails in one place.

    No intro text, no step line, no Run or Results tabs: the Guardrails
    workspace already has those steps.
    """
    store = _store()

    pending = st.session_state.pop("guardrail_workspace_pending", None)
    pending = _LIBRARY_ALIASES.get(pending, pending)

    if pending in LIBRARY_SECTIONS:
        st.session_state[LIBRARY_KEY] = pending

    flash = st.session_state.pop(FLASH_KEY, None)

    if flash:
        st.success(flash)

    section = st.radio(
        "Library",
        LIBRARY_SECTIONS,
        horizontal=True,
        key=LIBRARY_KEY,
        label_visibility="collapsed",
    )
    st.divider()

    if section == "Ready-made":
        _render_template_library()
        return

    if section == "Build your own":
        st.caption(
            "Set up one rule, try it on a sample response, then save it. "
            "Saved guardrails appear in Setup."
        )
        policy = _render_create()
        _render_test(policy)
        _render_save(policy, store)
        return

    _render_saved(store)