"""
Phase 1 smoke tests: the environment is complete enough to build on.

These tests check *setup*, not agent behaviour. They must pass without any
API key, so the project can always be started and reviewed offline.
"""

from __future__ import annotations

import importlib

import pytest

REQUIRED_MODULES = [
    "langgraph",
    "langgraph.graph",
    "langchain_core",
    "langchain_core.messages",
    "langchain_google_genai",
    "pydantic",
    "requests",
    "streamlit",
    "dotenv",
]


@pytest.mark.parametrize("module_name", REQUIRED_MODULES)
def test_required_dependency_imports(module_name: str) -> None:
    """Every declared dependency must actually be importable."""
    assert importlib.import_module(module_name) is not None


def test_project_root_is_importable() -> None:
    """config.py lives at the project root and must be importable from tests."""
    import config

    assert hasattr(config, "get_settings")


def test_settings_load_without_api_key() -> None:
    """Settings must load even when no key is configured (UI shows a hint then)."""
    from config import load_settings

    settings = load_settings()
    assert settings.gemini_model
    assert settings.max_optimization_cycles >= 1
    assert settings.http_timeout_seconds > 0
    assert isinstance(settings.has_llm_key, bool)


def test_safety_limits_are_sane() -> None:
    """The academic spec caps optimization cycles at three."""
    from config import load_settings

    settings = load_settings()
    assert 1 <= settings.max_optimization_cycles <= 3
    assert 0 <= settings.max_agent_retries <= 5
