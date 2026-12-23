"""Minimal, dependency-free arXiv search client.

arXiv exposes a free, key-less Atom API at export.arxiv.org/api/query. We hit it
with stdlib urllib and parse the Atom feed with xml.etree — no new requirements.

arXiv rate-limit policy (https://info.arxiv.org/help/api/tou.html):
  - Maximum 1 request per 3 seconds for automated clients
  - Clients must send a descriptive User-Agent header
  - Violating these results in HTTP 429 and temporary IP bans
We enforce the 3-second gap with _POLITENESS_DELAY and always send _USER_AGENT.
"""
import logging
import time
import urllib.parse
import urllib.request
from dataclasses import dataclass
from xml.etree import ElementTree as ET

logger = logging.getLogger("paper_assistant.arxiv")

_API_URL = "http://export.arxiv.org/api/query"
_HTTP_TIMEOUT = 30  # seconds
_POLITENESS_DELAY = 3.0  # seconds between requests, as required by arXiv ToS
_USER_AGENT = "MultiAgentPaperAssistant/1.0 (research project; contact via github)"

# Atom + arXiv XML namespaces used in the feed.
_NS = {
    "atom": "http://www.w3.org/2005/Atom",
    "arxiv": "http://arxiv.org/schemas/atom",
}


class ArxivError(Exception):
    """Raised when the arXiv API is unreachable or returns something unparseable."""


@dataclass
class ArxivPaper:
    title: str
    authors: list[str]
    summary: str
    url: str
    published: str  # ISO date string, e.g. "2023-01-15"


def _clean(text: str) -> str:
    """Collapse the whitespace/newlines arXiv injects into titles and abstracts."""
    return " ".join(text.split())


def _parse_entry(entry: ET.Element) -> ArxivPaper:
    title = _clean((entry.findtext("atom:title", default="", namespaces=_NS)))
    summary = _clean((entry.findtext("atom:summary", default="", namespaces=_NS)))
    url = entry.findtext("atom:id", default="", namespaces=_NS).strip()
    published = entry.findtext("atom:published", default="", namespaces=_NS)[:10]
    authors = [
        _clean(name.text or "")
        for name in entry.findall("atom:author/atom:name", _NS)
    ]
    return ArxivPaper(title=title, authors=authors, summary=summary, url=url, published=published)


def search_arxiv(query: str, max_results: int = 5) -> list[ArxivPaper]:
    """Search arXiv and return up to max_results papers, most relevant first.

    If `query` already carries an arXiv field operator (e.g. "all:", "ti:",
    "cat:") it is sent as-is; otherwise it is scoped to all fields. Raises
    ArxivError on any network or parse failure so the caller can degrade
    gracefully rather than crash the pipeline.
    """
    search_query = query if ":" in query else f"all:{query}"
    params = urllib.parse.urlencode({
        "search_query": search_query,
        "start": 0,
        "max_results": max_results,
        "sortBy": "relevance",
        "sortOrder": "descending",
    })
    request_url = f"{_API_URL}?{params}"
    logger.info("arXiv search: %r (max %d)", query, max_results)

    time.sleep(_POLITENESS_DELAY)  # respect arXiv rate-limit ToS
    req = urllib.request.Request(request_url, headers={"User-Agent": _USER_AGENT})
    try:
        with urllib.request.urlopen(req, timeout=_HTTP_TIMEOUT) as resp:
            raw = resp.read()
    except Exception as e:  # URLError, timeout, etc.
        raise ArxivError(f"arXiv request failed: {e}") from e

    try:
        root = ET.fromstring(raw)
    except ET.ParseError as e:
        raise ArxivError(f"could not parse arXiv response: {e}") from e

    papers = [_parse_entry(entry) for entry in root.findall("atom:entry", _NS)]
    logger.info("arXiv returned %d paper(s)", len(papers))
    return papers
