"""Runtime configuration. Everything is overridable via environment variables
(set in the systemd unit on the device), so the code never hardcodes hardware."""
import os
from pathlib import Path

# Where llama-server listens. Only reachable from this machine.
LLM_URL = os.environ.get("BLOCKY_LLM_URL", "http://127.0.0.1:8080")

# Where we keep the database and other state.
DATA_DIR = Path(os.environ.get("BLOCKY_DATA_DIR", "/opt/blocky/data"))
DB_PATH = DATA_DIR / "blocky.db"

# Chip-design programs the installer puts in <prefix>/ngspice (ngspice built with OSDI, which the distribution's package
# may lack) and <prefix>/eda (conda-eda: Yosys and OpenROAD, newer than the distribution's).
_TOOL_DIRS = {"ngspice": ("ngspice/bin",), "yosys": ("eda/bin",)}


def tool(name: str) -> str | None:
    """BLOCKY_<NAME>, else the installer's own copy beside the data folder or the process kits, else PATH."""
    import shutil

    env = os.environ.get(f"BLOCKY_{name.upper()}")
    if env and Path(env).is_file():
        return env
    prefixes = [DATA_DIR.parent] + ([Path(os.environ["BLOCKY_PDK_ROOT"]).parent] if os.environ.get("BLOCKY_PDK_ROOT") else [])
    for prefix in prefixes:
        for sub in _TOOL_DIRS.get(name, ()):
            p = prefix / sub / name
            if p.is_file() and os.access(p, os.X_OK):
                return str(p)
    return shutil.which(name)

# Built frontend (npm run build output).
FRONTEND_DIST = Path(
    os.environ.get(
        "BLOCKY_FRONTEND_DIST",
        Path(__file__).resolve().parents[2] / "frontend" / "dist",
    )
)

# How many past messages to send to the model with each request.
MAX_HISTORY_MESSAGES = int(os.environ.get("BLOCKY_MAX_HISTORY", "20"))

SYSTEM_PROMPT = os.environ.get(
    "BLOCKY_SYSTEM_PROMPT",
    "You are Blocky, a helpful AI assistant running fully locally on the user's "
    "own device. Be concise and accurate. Use Markdown when it helps.",
)
