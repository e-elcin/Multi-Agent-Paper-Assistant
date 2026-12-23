"""Tests for the related-work node's pure logic: term extraction, re-ranking,
id parsing, title/query derivation, and the hybrid query fallback."""
import pytest

from src.agents import related_work as rw
from src.tools.arxiv import ArxivError, ArxivPaper


def _paper(title, summary, url):
    return ArxivPaper(title=title, authors=["A"], summary=summary, url=url, published="2024-01-01")


def test_terms_drops_stopwords_and_short_tokens():
    terms = rw._terms("The Chain-of-Thought Model improves Reasoning")
    assert "chain-of-thought" in terms      # hyphenated token kept whole
    assert "reasoning" in terms
    assert "the" not in terms               # stopword
    assert "model" not in terms             # stopword
    assert "improves" not in terms          # stopword


def test_arxiv_id_strips_version():
    assert rw._arxiv_id("http://arxiv.org/abs/2410.03595v1") == "2410.03595"
    assert rw._arxiv_id("http://arxiv.org/abs/2410.03595v12") == "2410.03595"


def test_paper_title_is_first_nonempty_line():
    state = {"paper_text": "\n\n  My Great Paper  \nbody text\n"}
    assert rw._paper_title(state) == "My Great Paper"


def test_rerank_filters_self_offtopic_and_duplicates():
    title = "Self Consistency Improves Chain Of Thought Reasoning"
    summary = "sampling diverse reasoning paths marginalize"

    self_match = _paper(title, "irrelevant", "http://arxiv.org/abs/9999.0001v1")
    related = _paper(
        "Chain Of Thought Prompting Elicits Reasoning",
        "reasoning chain thought sampling",
        "http://arxiv.org/abs/2201.11903v1",
    )
    duplicate = _paper(  # same id as `related`, different version
        "Chain Of Thought Prompting Elicits Reasoning",
        "reasoning chain thought sampling",
        "http://arxiv.org/abs/2201.11903v6",
    )
    offtopic = _paper(
        "Quantum Cryptography Protocols",
        "qubits entanglement keys",
        "http://arxiv.org/abs/3030.0003v1",
    )

    result = rw._rerank([self_match, related, duplicate, offtopic], title, summary, top_n=5)
    urls = [p.url for p in result]

    assert related.url in urls
    assert self_match.url not in urls       # paper matched itself -> dropped
    assert offtopic.url not in urls         # zero overlap -> dropped
    assert urls.count(related.url) == 1     # duplicate id collapsed
    assert duplicate.url not in urls


def test_rerank_respects_top_n():
    title = "graph neural networks"
    summary = "graph neural networks message passing nodes edges"
    papers = [
        _paper(f"graph networks variant {i}", "graph neural networks nodes", f"http://arxiv.org/abs/100{i}.1v1")
        for i in range(10)
    ]
    assert len(rw._rerank(papers, title, summary, top_n=3)) == 3


def test_refine_query_uses_model_output(monkeypatch):
    monkeypatch.setattr(rw, "text_call", lambda prompt: "self-consistency chain-of-thought reasoning")
    state = {"paper_text": "Title Line\nbody", "summary": "a summary"}
    assert rw._refine_query(state) == "self-consistency chain-of-thought reasoning"


@pytest.mark.parametrize("proposed, expected", [
    ("GPT-3.5 reasoning", "GPT-3.5 reasoning"),
    ("Qwen2.5 GSM8K fine-tuning.", "Qwen2.5 GSM8K fine-tuning"),
    ("Here are the keywords. GPT-3.5 reasoning", "GPT-3.5 reasoning"),
])
def test_refine_query_keeps_version_numbers(monkeypatch, proposed, expected):
    monkeypatch.setattr(rw, "text_call", lambda prompt: proposed)
    assert rw._refine_query({"paper_text": "Title\nbody", "summary": "s"}) == expected


def test_refine_query_falls_back_to_title_on_junk(monkeypatch):
    monkeypatch.setattr(rw, "text_call", lambda prompt: "   ")  # empty/junk
    state = {"paper_text": "Reinforced Fine-Tuning for Reasoning\nbody", "summary": "s"}
    assert rw._refine_query(state) == "Reinforced Fine-Tuning for Reasoning"


def test_format_papers_numbers_entries():
    papers = [_paper("First", "abs one", "http://arxiv.org/abs/1.1v1"),
              _paper("Second", "abs two", "http://arxiv.org/abs/2.2v1")]
    out = rw._format_papers(papers)
    assert "[1] First" in out
    assert "[2] Second" in out


_STATE = {"paper_text": "A Paper Title\nbody"}


def test_empty_search_is_not_reported_as_network_error(monkeypatch):
    monkeypatch.setattr(rw, "text_call", lambda prompt: "some keywords")
    monkeypatch.setattr(rw, "search_arxiv", lambda query, max_results: [])
    out = rw.related_work(_STATE)
    assert "No closely related papers" in out["related_work"]
    assert "network error" not in out["related_work"]
    assert out["related_work_sources"] == ""


def test_failed_search_retries_then_reports_network_error(monkeypatch):
    attempts, waits = [], []

    def fail(query, max_results):
        attempts.append(query)
        raise ArxivError("down")

    monkeypatch.setattr(rw, "text_call", lambda prompt: "some keywords")
    monkeypatch.setattr(rw, "search_arxiv", fail)
    monkeypatch.setattr(rw.time, "sleep", waits.append)
    out = rw.related_work(_STATE)
    assert "network error" in out["related_work"]
    assert len(attempts) == 3
    assert waits == [10, 20]  # no pointless wait after the last attempt
