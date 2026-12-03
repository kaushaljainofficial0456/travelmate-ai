"""
Central configuration for TravelMate AI.

One place that reads `.env`, so no other module has to know about
environment variables or provider quirks.
"""

from __future__ import annotations

import os
from dataclasses import dataclass
from pathlib import Path

from dotenv import load_dotenv

# Load .env from the project root exactly once, without overriding real
# environment variables that the user may have exported.
PROJECT_ROOT = Path(__file__).resolve().parent
load_dotenv(PROJECT_ROOT / ".env", override=False)


class ConfigError(RuntimeError):
    """Raised when a required setting is missing or invalid."""


def _int_env(name: str, default: int) -> int:
    raw = os.getenv(name, "").strip()
    if not raw:
        return default
    try:
        return int(raw)
    except ValueError as exc:
        raise ConfigError(f"{name} must be an integer, got {raw!r}") from exc


def _float_env(name: str, default: float) -> float:
    raw = os.getenv(name, "").strip()
    if not raw:
        return default
    try:
        return float(raw)
    except ValueError as exc:
        raise ConfigError(f"{name} must be a number, got {raw!r}") from exc


@dataclass(frozen=True)
class Settings:
    """Immutable runtime settings for the whole application."""

    gemini_api_key: str
    gemini_model: str
    llm_temperature: float
    max_optimization_cycles: int
    max_agent_retries: int
    http_timeout_seconds: int
    user_agent: str
    tavily_api_key: str

    @property
    def has_llm_key(self) -> bool:
        return bool(self.gemini_api_key)


def load_settings() -> Settings:
    """Read settings from the environment. Does not require the API key."""
    return Settings(
        # langchain-google-genai accepts GEMINI_API_KEY or GOOGLE_API_KEY.
        gemini_api_key=(
            os.getenv("GEMINI_API_KEY", "").strip()
            or os.getenv("GOOGLE_API_KEY", "").strip()
        ),
        gemini_model=os.getenv("GEMINI_MODEL", "gemini-2.5-flash").strip(),
        llm_temperature=_float_env("LLM_TEMPERATURE", 0.2),
        max_optimization_cycles=_int_env("MAX_OPTIMIZATION_CYCLES", 3),
        max_agent_retries=_int_env("MAX_AGENT_RETRIES", 2),
        http_timeout_seconds=_int_env("HTTP_TIMEOUT_SECONDS", 20),
        user_agent=os.getenv(
            "USER_AGENT",
            "travelmate-ai-academic-project (student@example.edu)",
        ).strip(),
        tavily_api_key=os.getenv("TAVILY_API_KEY", "").strip(),
    )


_settings: Settings | None = None


def get_settings() -> Settings:
    """Cached accessor so the .env file is parsed only once per process."""
    global _settings
    if _settings is None:
        _settings = load_settings()
    return _settings


def require_llm_key() -> str:
    """Return the Gemini key or raise a readable error for the UI."""
    settings = get_settings()
    if not settings.gemini_api_key:
        raise ConfigError(
            "No LLM API key found. Copy .env.example to .env and set "
            "GEMINI_API_KEY (free key: https://aistudio.google.com/apikey)."
        )
    return settings.gemini_api_key
