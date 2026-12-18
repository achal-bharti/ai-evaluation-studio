"""List places where an API key or token seems to be written directly in the code.

Run from the project folder:   python find_secrets.py
It only reads files and never prints a full secret. Move each finding to an
environment variable (see .env.example) and read it with os.environ.get("NAME").
"""

import re
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent
SKIP_DIRS = {".venv", "venv", "env", ".git", "node_modules", "__pycache__", "runs", ".pytest_cache", "site-packages"}
SUFFIXES = {".py", ".json", ".yaml", ".yml", ".toml", ".ini", ".cfg", ".txt", ".js", ".ts"}
PATTERNS = [
    ("Google / Gemini API key", re.compile(r"AIza[0-9A-Za-z_\-]{30,}")),
    ("Groq API key", re.compile(r"gsk_[0-9A-Za-z]{20,}")),
    ("OpenAI-style key", re.compile(r"sk-(?:proj-)?[0-9A-Za-z_\-]{20,}")),
    ("GitHub token", re.compile(r"gh[pousr]_[0-9A-Za-z]{30,}")),
    ("LangSmith / LangChain key", re.compile(r"lsv2_[0-9A-Za-z_]{20,}")),
    ("key assigned in code", re.compile(r"""(?i)\b[\w.]*(?:api[_-]?key|secret|token|password)\b["']?\s*[:=]\s*["']([^"'\s]{12,})["']""")),
]
SAFE_VALUES = re.compile(r"(?i)^(your|xxx|changeme|example|placeholder|<|\$\{|os\.environ|none|null|test)")


def mask(value):
    return value[:4] + "..." + value[-2:] if len(value) > 8 else "***"


findings = 0

for path in sorted(ROOT.rglob("*")):
    if not path.is_file() or path.suffix.lower() not in SUFFIXES or SKIP_DIRS & set(path.relative_to(ROOT).parts):
        continue

    if path.name in ("find_secrets.py", ".env.example", "token.txt") or path.name.startswith("test_"):
        continue

    try:
        lines = path.read_text(encoding="utf-8", errors="replace").splitlines()
    except OSError:
        continue

    for number, line in enumerate(lines, start=1):
        for label, pattern in PATTERNS:
            match = pattern.search(line)

            if not match:
                continue

            value = match.group(1) if match.groups() else match.group(0)

            if SAFE_VALUES.search(value):
                continue

            findings += 1
            print(f"{path.relative_to(ROOT)}:{number}  {label}: {mask(value)}")
            break

if (ROOT / ".env").is_file():
    print("\nNote: a .env file exists. Make sure it is listed in .gitignore and never committed.")

print(f"\n{findings} possible secret(s) found." if findings else "\nNo hard-coded secrets found.")
sys.exit(1 if findings else 0)
