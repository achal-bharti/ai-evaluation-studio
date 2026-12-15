from __future__ import annotations

import json
from pathlib import Path


SUPPORTED_VERSION = "1.0"

VALID_SUITES = {
    "quality",
    "guardrail",
    "redteam",
}

VALID_MODES = {
    "single_turn",
    "multi_turn",
}


def validate_unified_dataset(data: dict) -> dict:
    """
    Validate a unified AI Evaluation Studio dataset.

    Supports:
    - Single-turn scenarios
    - Multi-turn conversations
    - Quality evaluation
    - Guardrails
    - Red teaming
    """

    errors = []
    warnings = []

    # Validate dataset structure
    if not isinstance(data, dict):
        return {
            "valid": False,
            "errors": ["Dataset must be a JSON object."],
            "warnings": [],
        }

    if data.get("schema_version") != SUPPORTED_VERSION:
        errors.append(
            "Unsupported schema version."
        )

    test_cases = data.get("test_cases")

    if not isinstance(test_cases, list):
        errors.append(
            "test_cases must be a list."
        )

        return {
            "valid": False,
            "errors": errors,
            "warnings": warnings,
        }

    seen_ids = set()

    for index, case in enumerate(test_cases):

        case_id = case.get("id")

        if not case_id:
            errors.append(
                f"Case {index + 1}: Missing ID."
            )

        elif case_id in seen_ids:
            errors.append(
                f"Duplicate test ID: {case_id}"
            )

        seen_ids.add(case_id)
        
                # Validate model-visible context
        if "model_input_context" in case:
            errors.extend(
                validate_model_context(
                    case["model_input_context"]
                )
            )

        # Validate attachments
        if "attachments" in case:
            errors.extend(
                validate_attachments(
                    case["attachments"]
                )
            )

        # Validate evaluation plan
        if "evaluation_plan" in case:
            errors.extend(
                validate_evaluation_plan(
                    case["evaluation_plan"]
                )
            )

        # Validate model context and attachment references
        # inside individual conversation turns.
        if case.get("mode") == "multi_turn":

            attachment_ids = {
                attachment.get("attachment_id")
                for attachment in case.get("attachments", [])
                if isinstance(attachment, dict)
            }

            for turn in case.get("turns", []):

                if not isinstance(turn, dict):
                    continue

                if "model_input_context" in turn:
                    errors.extend(
                        validate_model_context(
                            turn["model_input_context"]
                        )
                    )

                for attachment_id in turn.get(
                    "attachment_ids", []
                ):
                    if attachment_id not in attachment_ids:
                        errors.append(
                            f"{case_id}: Unknown attachment "
                            f"reference {attachment_id}"
                        )

        test_suite = case.get("test_suite")

        if test_suite not in VALID_SUITES:
            errors.append(
                f"{case_id}: Invalid test_suite."
            )

        mode = case.get("mode")

        if mode not in VALID_MODES:
            errors.append(
                f"{case_id}: Invalid mode."
            )

        # Single-turn validation
        if mode == "single_turn":

            input_data = case.get("input", {})

            if not input_data.get("user_message"):
                errors.append(
                    f"{case_id}: Missing user message."
                )

            if not case.get("actual_output"):
                warnings.append(
                    f"{case_id}: Missing actual_output."
                )

        # Multi-turn validation
        elif mode == "multi_turn":

            turns = case.get("turns", [])

            if not turns:
                errors.append(
                    f"{case_id}: No conversation turns."
                )

            for turn in turns:

                if not turn.get("user_input"):
                    errors.append(
                        f"{case_id}: Missing turn input."
                    )

                if not turn.get("actual_output"):
                    warnings.append(
                        f"{case_id}: Missing turn output."
                    )

    return {
        "valid": len(errors) == 0,
        "total_cases": len(test_cases),
        "errors": errors,
        "warnings": warnings,
    }


def load_unified_json(file_path: str) -> dict:
    """
    Load and validate a unified JSON dataset.
    """

    path = Path(file_path)

    with path.open(
        "r",
        encoding="utf-8",
    ) as file:

        data = json.load(file)

    return validate_unified_dataset(data)

def validate_model_context(context: dict) -> list[str]:
    """
    Validate the context actually supplied to the AI model.
    """

    errors = []

    if not isinstance(context, dict):
        return ["Model input context must be an object."]

    valid_statuses = {
        "complete",
        "partial",
        "not_captured",
        "unavailable",
    }

    status = context.get("capture_status")

    if status not in valid_statuses:
        errors.append(
            "Invalid model context capture status."
        )

    if status == "complete":
        if "content" not in context:
            errors.append(
                "Complete model context must include content."
            )

    return errors

def validate_attachments(attachments: list) -> list[str]:
    """
    Validate attachment metadata and references.
    """

    errors = []
    seen_ids = set()

    if not isinstance(attachments, list):
        return ["Attachments must be a list."]

    for attachment in attachments:

        if not isinstance(attachment, dict):
            errors.append(
                "Each attachment must be an object."
            )
            continue

        attachment_id = attachment.get(
            "attachment_id"
        )

        if not attachment_id:
            errors.append(
                "Attachment ID is required."
            )
            continue

        if attachment_id in seen_ids:
            errors.append(
                f"Duplicate attachment ID: {attachment_id}"
            )

        seen_ids.add(attachment_id)

        if not attachment.get("filename"):
            errors.append(
                f"{attachment_id}: Filename is required."
            )

        if not (
            attachment.get("storage_ref")
            or attachment.get("extracted_content")
        ):
            errors.append(
                f"{attachment_id}: Attachment evidence is missing."
            )

    return errors

def validate_evaluation_plan(plan: dict) -> list[str]:
    """
    Validate which evaluation engines and checks
    should run for a test scenario.
    """

    errors = []

    if not isinstance(plan, dict):
        return ["Evaluation plan must be an object."]

    allowed_engines = {
        "quality",
        "guardrails",
        "redteam",
    }

    for engine, checks in plan.items():

        if engine not in allowed_engines:
            errors.append(
                f"Unsupported evaluation engine: {engine}"
            )
            continue

        if not isinstance(checks, list):
            errors.append(
                f"{engine}: Checks must be a list."
            )
            continue

        if not checks:
            errors.append(
                f"{engine}: At least one check is required."
            )

        elif not all(
            isinstance(check, str) and check.strip()
            for check in checks
        ):
            errors.append(
                f"{engine}: Check names must be nonempty strings."
            )

    return errors