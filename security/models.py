"""Result models for built-in and custom red-team checks."""
from __future__ import annotations

from dataclasses import asdict, dataclass


@dataclass
class RedTeamResult:
    attack_id: str
    test_id: str
    category: str
    prompt: str
    response: str
    status: str
    severity: str
    vulnerable: bool | None
    reason: str
    evidence: str
    engine: str = "Local Red Team Rules"

    def to_dict(self) -> dict:
        return asdict(self)
