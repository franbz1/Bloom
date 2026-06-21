"""Unit tests for the determinism knobs exposed via Settings (no services)."""

from rag.config import Settings


def test_determinism_knobs_have_sensible_defaults():
    settings = Settings(openai_api_key="test-key")
    assert settings.temperature == 0.0
    assert settings.top_p == 1.0


def test_determinism_knobs_read_from_env(monkeypatch):
    monkeypatch.setenv("TEMPERATURE", "0.7")
    monkeypatch.setenv("TOP_P", "0.9")
    settings = Settings(openai_api_key="test-key")
    assert settings.temperature == 0.7
    assert settings.top_p == 0.9
