"""Tests for the shared LLM client's prompt-preview truncation."""
from src.llm import client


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
