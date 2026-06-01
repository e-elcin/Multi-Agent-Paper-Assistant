"""Tests for deterministic source-list insertion into the final report."""
from src.agents.reviewer import _append_sources

_SOURCES = "- [Paper A](http://arxiv.org/abs/1.1v1) (2024-01-01)\n- [Paper B](http://arxiv.org/abs/2.2v1) (2024-02-02)"


def test_inserted_before_conclusion():
    report = (
        "## Related Work / How This Fits the Field\n"
        "Prose about the field.\n\n"
        "## Conclusion\n"
        "Wraps up."
    )
    out = _append_sources(report, _SOURCES)
    related_idx = out.index("**Related papers (arXiv):**")
    conclusion_idx = out.index("## Conclusion")
    # The list sits inside Related Work, ahead of the Conclusion.
    assert related_idx < conclusion_idx
    assert "Paper A" in out and "Paper B" in out


def test_appended_at_end_when_no_conclusion():
    report = "## Related Work\nProse only."
    out = _append_sources(report, _SOURCES)
    assert out.rstrip().endswith("(2024-02-02)")
    assert "**Related papers (arXiv):**" in out


def test_empty_sources_is_noop():
    report = "## Conclusion\nDone."
    assert _append_sources(report, "") == report
