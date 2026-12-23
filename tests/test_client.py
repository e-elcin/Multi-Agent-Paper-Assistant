"""Tests for the shared LLM client's prompt-preview truncation."""
import importlib

import pytest

from src.llm import client

_ENV_VARS = ("OLLAMA_BASE_URL", "OLLAMA_TEXT_MODEL", "OLLAMA_VISION_MODEL")


def test_preview_returns_short_text_unchanged():
    assert client._preview("a short prompt") == "a short prompt"


def test_preview_truncates_long_text():
    long = "x" * 5000
    out = client._preview(long)
    assert "chars omitted" in out
    assert len(out) < len(long)
    # Head and tail of the original are preserved around the elision.
    assert out.startswith("x")
    assert out.endswith("x")


def test_preview_disabled_with_zero_threshold(monkeypatch):
    monkeypatch.setattr(client, "_MAX_PROMPT_LOG_CHARS", 0)
    long = "y" * 5000
    assert client._preview(long) == long


@pytest.fixture
def reload_client(monkeypatch):
    """Reload the client under a given environment, then restore it."""
    def _reload(**env):
        for name in _ENV_VARS:
            monkeypatch.delenv(name, raising=False)
        for name, value in env.items():
            monkeypatch.setenv(name, value)
        return importlib.reload(client)

    yield _reload
    monkeypatch.undo()
    importlib.reload(client)


def test_default_models(reload_client):
    c = reload_client()
    assert (c.TEXT_MODEL, c.VISION_MODEL) == ("qwen2.5:3b", "gemma3:4b")


def test_env_overrides_models_and_server(reload_client):
    c = reload_client(
        OLLAMA_BASE_URL="http://example.test:9999",
        OLLAMA_TEXT_MODEL="text-x",
        OLLAMA_VISION_MODEL="vision-x",
    )
    assert (c.TEXT_MODEL, c.VISION_MODEL) == ("text-x", "vision-x")
    assert str(c._client._client.base_url).rstrip("/") == "http://example.test:9999"
