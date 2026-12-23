"""Tests for the arXiv client — Atom parsing and query construction, no network."""
import urllib.parse

import pytest

from src.tools import arxiv
from src.tools.arxiv import ArxivError, search_arxiv

_SAMPLE_FEED = b"""<?xml version="1.0" encoding="UTF-8"?>
<feed xmlns="http://www.w3.org/2005/Atom" xmlns:arxiv="http://arxiv.org/schemas/atom">
  <entry>
    <id>http://arxiv.org/abs/2301.00001v1</id>
    <published>2023-01-15T00:00:00Z</published>
    <title>A Great
    Paper   on Reasoning</title>
    <summary>  This is   the abstract
    spanning lines.  </summary>
    <author><name>Alice Smith</name></author>
    <author><name>Bob Jones</name></author>
  </entry>
  <entry>
    <id>http://arxiv.org/abs/2302.00002v3</id>
    <published>2023-02-20T00:00:00Z</published>
    <title>Second Paper</title>
    <summary>Another abstract.</summary>
    <author><name>Carol Lee</name></author>
  </entry>
</feed>"""


@pytest.fixture(autouse=True)
def _no_politeness_delay(monkeypatch):
    monkeypatch.setattr(arxiv, "_POLITENESS_DELAY", 0)


class _FakeResp:
    def __init__(self, data: bytes):
        self._data = data

    def read(self) -> bytes:
        return self._data

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        return False


def _patch_urlopen(monkeypatch, data: bytes, capture: dict | None = None):
    def fake_urlopen(request, timeout=None):
        if capture is not None:
            capture["url"] = request.full_url
            capture["user_agent"] = request.get_header("User-agent")
        return _FakeResp(data)

    monkeypatch.setattr(arxiv.urllib.request, "urlopen", fake_urlopen)


def test_parses_entries(monkeypatch):
    _patch_urlopen(monkeypatch, _SAMPLE_FEED)
    papers = search_arxiv("reasoning", max_results=5)

    assert len(papers) == 2
    first = papers[0]
    # Whitespace/newlines collapsed.
    assert first.title == "A Great Paper on Reasoning"
    assert first.summary == "This is the abstract spanning lines."
    assert first.url == "http://arxiv.org/abs/2301.00001v1"
    assert first.published == "2023-01-15"
    assert first.authors == ["Alice Smith", "Bob Jones"]
    assert papers[1].authors == ["Carol Lee"]


def test_bare_query_scoped_to_all_fields(monkeypatch):
    capture = {}
    _patch_urlopen(monkeypatch, _SAMPLE_FEED, capture)
    search_arxiv("chain of thought", max_results=3)

    qs = urllib.parse.parse_qs(urllib.parse.urlparse(capture["url"]).query)
    assert qs["search_query"] == ["all:chain of thought"]
    assert qs["max_results"] == ["3"]
    assert capture["user_agent"] == arxiv._USER_AGENT


def test_field_operator_query_passed_through(monkeypatch):
    capture = {}
    _patch_urlopen(monkeypatch, _SAMPLE_FEED, capture)
    search_arxiv("cat:cs.CL AND all:reasoning")

    qs = urllib.parse.parse_qs(urllib.parse.urlparse(capture["url"]).query)
    assert qs["search_query"] == ["cat:cs.CL AND all:reasoning"]


def test_network_failure_raises_arxiv_error(monkeypatch):
    def boom(url, timeout=None):
        raise OSError("connection refused")

    monkeypatch.setattr(arxiv.urllib.request, "urlopen", boom)
    with pytest.raises(ArxivError):
        search_arxiv("anything")


def test_unparseable_response_raises_arxiv_error(monkeypatch):
    _patch_urlopen(monkeypatch, b"this is not xml <<<")
    with pytest.raises(ArxivError):
        search_arxiv("anything")
