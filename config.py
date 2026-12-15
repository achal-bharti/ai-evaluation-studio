import os
import shutil
from pathlib import Path

# GitHub Copilot CLI executable. COPILOT_PATH wins, then PATH discovery,
# then the original workstation location for backward compatibility.
_configured_copilot = os.getenv("COPILOT_PATH") or shutil.which("copilot")
COPILOT_PATH = Path(
    _configured_copilot
    or r"C:\Users\Achal.Bharti\AppData\Local\GitHubCopilotCLI\copilot.exe"
)

# Maximum time for one judge request
COPILOT_TIMEOUT = int(os.getenv("COPILOT_TIMEOUT", "180"))