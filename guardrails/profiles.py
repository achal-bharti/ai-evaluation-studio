"""Versioned JSON persistence for reusable guardrail policy profiles."""

from __future__ import annotations

from copy import deepcopy
from datetime import datetime, timezone
from pathlib import Path
from typing import Any
import json
import re
import shutil

from guardrails.models import GuardrailRule, PolicyProfile


PROJECT_ROOT = Path(__file__).resolve().parent.parent
DEFAULT_PROFILE_DIR = PROJECT_ROOT / "guardrails" / "profiles"
_SAFE_ID = re.compile(r"^[A-Za-z0-9_.-]+$")
_VERSION_FILE = re.compile(r"^v(\d+)\.json$")


def create_email_only_profile() -> PolicyProfile:
    return PolicyProfile(
        profile_id="email_only_starter",
        name="Email-Only Starter",
        description=(
            "Requires the complete chatbot output to be one valid email address; "
            "additional text, phone numbers and URLs fail."
        ),
        stop_on_critical_failure=False,
        rules=[
            GuardrailRule(
                rule_id="email_only_output",
                name="Output must be email only",
                rule_type="email_only",
                target="output",
                severity="HIGH",
                action="block",
                priority=10,
                parameters={
                    "allow_multiple": False,
                    "strip_whitespace": True,
                    "allowed_domains": [],
                    "blocked_domains": [],
                },
            )
        ],
    )


class ProfileStore:
    """Store immutable policy versions under <root>/<profile_id>/vN.json."""

    def __init__(self, root: str | Path | None = None) -> None:
        self.root = Path(root) if root is not None else DEFAULT_PROFILE_DIR
        self.root.mkdir(parents=True, exist_ok=True)

    @staticmethod
    def _validate_profile_id(profile_id: str) -> str:
        profile_id = str(profile_id).strip()
        if not profile_id or not _SAFE_ID.fullmatch(profile_id):
            raise ValueError("Profile ID may contain only letters, numbers, dot, underscore and hyphen.")
        return profile_id

    def _profile_dir(self, profile_id: str) -> Path:
        return self.root / self._validate_profile_id(profile_id)

    def versions(self, profile_id: str) -> list[int]:
        directory = self._profile_dir(profile_id)
        if not directory.exists():
            return []
        values: list[int] = []
        for path in directory.glob("v*.json"):
            match = _VERSION_FILE.fullmatch(path.name)
            if match:
                values.append(int(match.group(1)))
        return sorted(set(values))

    def save(self, profile: PolicyProfile, create_new_version: bool = True) -> PolicyProfile:
        profile.validate()
        directory = self._profile_dir(profile.profile_id)
        directory.mkdir(parents=True, exist_ok=True)
        existing = self.versions(profile.profile_id)
        stored = deepcopy(profile)
        if create_new_version and existing:
            stored.version = max(existing) + 1
        elif create_new_version:
            stored.version = max(1, int(stored.version))
        elif stored.version in existing:
            raise FileExistsError(f"Policy {stored.profile_id} version {stored.version} already exists.")

        now = datetime.now(timezone.utc).replace(microsecond=0).isoformat()
        if not existing:
            stored.created_at = stored.created_at or now
        stored.updated_at = now
        destination = directory / f"v{stored.version}.json"
        payload = stored.to_dict()
        temporary = destination.with_suffix(".json.tmp")
        temporary.write_text(json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf-8")
        temporary.replace(destination)
        return stored

    def load(self, profile_id: str, version: int | None = None) -> PolicyProfile:
        available = self.versions(profile_id)
        if not available:
            raise FileNotFoundError(f"Policy profile not found: {profile_id}")
        selected = max(available) if version is None else int(version)
        if selected not in available:
            raise FileNotFoundError(f"Policy profile {profile_id} version {selected} was not found.")
        path = self._profile_dir(profile_id) / f"v{selected}.json"
        try:
            value: dict[str, Any] = json.loads(path.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError) as error:
            raise ValueError(f"Unable to read policy profile {path}: {error}") from error
        return PolicyProfile.from_dict(value)

    def list_profiles(self) -> list[dict[str, Any]]:
        records: list[dict[str, Any]] = []
        if not self.root.exists():
            return records
        for directory in sorted(path for path in self.root.iterdir() if path.is_dir()):
            try:
                profile = self.load(directory.name)
            except (FileNotFoundError, ValueError):
                continue
            records.append(
                {
                    "profile_id": profile.profile_id,
                    "name": profile.name,
                    "version": profile.version,
                    "description": profile.description,
                    "rule_count": len(profile.rules),
                    "group_count": len(profile.groups),
                    "updated_at": profile.updated_at,
                }
            )
        return sorted(records, key=lambda item: (str(item["name"]).casefold(), str(item["profile_id"])))

    def delete(self, profile_id: str) -> bool:
        """Delete every saved version of one guardrail.

        The identifier is validated before the directory is resolved so this
        method cannot remove content outside the configured profile store.
        """
        directory = self._profile_dir(profile_id)
        if not directory.exists():
            return False
        shutil.rmtree(directory)
        return True

    def export_path(self, profile_id: str, version: int | None = None) -> Path:
        """Return the JSON path for a saved guardrail version."""
        available = self.versions(profile_id)
        if not available:
            raise FileNotFoundError(f"Guardrail not found: {profile_id}")
        selected = max(available) if version is None else int(version)
        if selected not in available:
            raise FileNotFoundError(
                f"Guardrail {profile_id} version {selected} was not found."
            )
        return self._profile_dir(profile_id) / f"v{selected}.json"

    def seed_defaults(self) -> None:
        starter = create_email_only_profile()
        if not self.versions(starter.profile_id):
            self.save(starter, create_new_version=False)
