"""Fast local verification for the parameterized Email-Only policy."""

from pathlib import Path
import sys


PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from guardrails.engine import preview_policy
from guardrails.profiles import create_email_only_profile


CASES = {
    "support@example.com": "PASS",
    "Contact support@example.com": "FAIL",
    "support@example.com, 9876543210": "FAIL",
    "https://example.com": "FAIL",
}


def main() -> None:
    policy = create_email_only_profile()
    failures = []
    for value, expected in CASES.items():
        results = preview_policy(policy, output_text=value)
        actual = str(results.iloc[0]["status"])
        print(f"{actual:4}  {value}")
        if actual != expected:
            failures.append((value, expected, actual))
    if failures:
        raise SystemExit(f"Guardrail verification failed: {failures}")
    print("Email-Only verification: PASS")


if __name__ == "__main__":
    main()
