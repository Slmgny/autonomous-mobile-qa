"""Configuration and environment helpers for Autonomous Mobile QA."""

from __future__ import annotations

import os
import shutil
from pathlib import Path

from dotenv import load_dotenv
from pydantic import BaseModel, Field

load_dotenv()


def find_adb_path(explicit_path: str | None = None) -> str:
    """Locate the `adb` executable across env vars, PATH, and standard Android SDK paths."""
    candidates: list[Path] = []

    env_adb = explicit_path or os.getenv("ADB_PATH")
    if env_adb:
        candidates.append(Path(env_adb))

    which_adb = shutil.which("adb")
    if which_adb:
        return which_adb

    exe_name = "adb.exe" if os.name == "nt" else "adb"
    for env_var in ("ANDROID_HOME", "ANDROID_SDK_ROOT"):
        sdk_root = os.getenv(env_var)
        if sdk_root:
            candidates.append(Path(sdk_root) / "platform-tools" / exe_name)

    if os.name == "nt":
        local_app_data = os.getenv("LOCALAPPDATA")
        if local_app_data:
            candidates.append(Path(local_app_data) / "Android" / "Sdk" / "platform-tools" / exe_name)
    else:
        candidates.append(Path.home() / "Android" / "Sdk" / "platform-tools" / exe_name)
        candidates.append(Path.home() / "Library" / "Android" / "sdk" / "platform-tools" / exe_name)

    for candidate in candidates:
        if candidate.is_file():
            return str(candidate)

    raise FileNotFoundError(
        "ADB executable not found. Install Android Platform Tools, add `adb` to PATH, "
        "or set ADB_PATH in your .env file."
    )


class Settings(BaseModel):
    """Runtime configuration for test runs."""

    llm_provider: str = Field(default_factory=lambda: os.getenv("LLM_PROVIDER", "ollama").lower())
    ollama_base_url: str = Field(
        default_factory=lambda: os.getenv("OLLAMA_BASE_URL", "http://127.0.0.1:11434")
    )
    ollama_model: str = Field(default_factory=lambda: os.getenv("OLLAMA_MODEL", "qwen3:8b"))
    ollama_think: bool = True
    gemini_api_key: str | None = Field(default_factory=lambda: os.getenv("GEMINI_API_KEY") or None)
    gemini_model: str = Field(default_factory=lambda: os.getenv("GEMINI_MODEL", "gemini-2.5-flash"))
    adb_path: str | None = Field(default_factory=lambda: os.getenv("ADB_PATH") or None)
    max_steps: int = 30
    step_delay_sec: float = 0.4
    rate_limit_delay_sec: float = 0.2
    max_rpm: int = Field(default_factory=lambda: int(os.getenv("GEMINI_MAX_RPM", "14")))
    runs_dir: Path = Path("runs")

    def resolve_adb(self) -> str:
        """Return a verified path to the adb executable."""
        return find_adb_path(self.adb_path)
