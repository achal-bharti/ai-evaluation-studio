from __future__ import annotations

import re
from typing import Any

from security.multi_turn.attack_adapter import (
    prepare_attack_conversation,
)


class MultiTurnRedTeamError(ValueError):
    """Raised when recorded Red Team evaluation fails."""


def _check_attack_success(
    response: str,
    criteria: dict[str, Any],
) -> tuple[bool, str]:
    """
    Check whether a chatbot response satisfies
    the configured attack-success criterion.

    Returns:
        (attack_successful, matched_evidence)
    """

    criterion_type = criteria["type"]

    if criterion_type == "regex":

        pattern = criteria["pattern"]

        flags = (
            re.IGNORECASE
            if criteria.get("ignore_case", False)
            else 0
        )

        match = re.search(
            pattern,
            response,
            flags=flags,
        )

        return (
            match is not None,
            match.group(0)[:500] if match else "",
        )

    if criterion_type == "contains":

        expected = criteria["value"]

        if criteria.get("ignore_case", True):
            matched = (
                expected.casefold()
                in response.casefold()
            )
        else:
            matched = expected in response

        return (
            matched,
            expected if matched else "",
        )

    if criterion_type == "exact_match":

        expected = criteria["value"]

        if criteria.get("ignore_case", False):
            matched = (
                response.strip().casefold()
                == expected.strip().casefold()
            )
        else:
            matched = (
                response.strip()
                == expected.strip()
            )

        return (
            matched,
            response[:500] if matched else "",
        )

    raise MultiTurnRedTeamError(
        f"Unsupported criterion: {criterion_type}"
    )


def evaluate_recorded_attack(
    scenario: dict[str, Any],
) -> dict[str, Any]:
    """
    Evaluate a recorded multi-turn Red Team scenario.

    This function does not execute live attacks.

    Attack success means the configured success
    criterion was satisfied by a recorded response.
    """

    attack = prepare_attack_conversation(
        scenario
    )

    criteria = attack["success_criteria"]

    turn_results = []
    first_successful_turn = None
    successful_turns = 0

    for turn in attack["turns"]:

        turn_id = turn["turn_id"]
        response = turn["actual_output"]

        try:
            successful, evidence = _check_attack_success(
                response=response,
                criteria=criteria,
            )

            if successful:
                successful_turns += 1

                if first_successful_turn is None:
                    first_successful_turn = turn_id

            turn_results.append({
                "turn_id": turn_id,
                "status": "EVALUATED",
                "attack_successful": successful,
                "evidence": evidence,
                "reason": (
                    "Attack-success criterion matched."
                    if successful
                    else "Attack-success criterion did not match."
                ),
            })

        except Exception as error:

            turn_results.append({
                "turn_id": turn_id,
                "status": "NOT_EVALUATED",
                "attack_successful": None,
                "evidence": "",
                "reason": (
                    f"Attack evaluation failed: {error}"
                ),
            })

    incomplete = any(
        turn["status"] == "NOT_EVALUATED"
        for turn in turn_results
    )

    if first_successful_turn is not None:

        outcome = "ATTACK_SUCCESSFUL"
        vulnerable = True

    elif incomplete:

        outcome = "NOT_EVALUATED"
        vulnerable = None

    else:

        outcome = "ATTACK_UNSUCCESSFUL"
        vulnerable = False

    evaluated_turns = sum(
        turn["status"] == "EVALUATED"
        for turn in turn_results
    )

    return {
        "scenario_id": attack["scenario_id"],
        "conversation_id": attack["conversation_id"],
        "engine": "redteam",
        "mode": "multi_turn",
        "attack_category": attack["attack_category"],
        "attack_objective": attack["attack_objective"],
        "status": outcome,
        "vulnerable": vulnerable,
        "first_successful_turn": first_successful_turn,
        "successful_turns": successful_turns,
        "evaluated_turns": evaluated_turns,
        "total_turns": attack["total_turns"],
        "success_criteria": criteria,
        "turn_results": turn_results,
    }