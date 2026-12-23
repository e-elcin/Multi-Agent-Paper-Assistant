import logging
import re
import time

from src.graph.state import PaperState
from src.llm.client import text_call
from src.tools.arxiv import search_arxiv, ArxivError, ArxivPaper
from src.utils.tracing import logged_node

logger = logging.getLogger("paper_assistant")

_MAX_RESULTS = 5          # how many related papers end up in the report
_CANDIDATE_POOL = 24      # over-fetch this many, then re-rank locally for relevance
_MAX_ATTEMPTS = 3         # tries before giving up on an unreachable arXiv

# Step 1 (hybrid): let the model propose a SPECIFIC query, but keep a deterministic
# fallback so a junk/empty model response can't break us. We steer it toward method
# and task names — those make arXiv results specific; generic words ("model",
# "learning") make them loose.
_QUERY_PROMPT = """You are building an arXiv search to find papers closely related to the one below.
Output ONE line of 4-8 search keywords capturing its SPECIFIC method names, task names,
and techniques (e.g. "chain-of-thought self-consistency GSM8K"). Avoid generic words like
"model", "learning", "approach". No punctuation, no quotes, no explanation.

TITLE: {title}

SUMMARY:
{summary}"""

# Step 2: synthesize how the paper sits in the literature, grounded in the abstracts.
_SYNTHESIS_PROMPT = """You are situating a paper within its field. Below is the paper under review,
followed by abstracts of the most closely related papers retrieved from arXiv (ranked by
relevance to this paper). Reference them by their [number].

Write 2-4 paragraphs that are SPECIFIC and grounded in the abstracts:
- How each related work concretely connects (shared method, task, or problem)
- What this paper would be directly compared or contrasted against
- Competing or follow-up directions the related papers represent
Do not discuss papers that are not actually relevant; if a retrieved paper is off-topic, say so briefly.

PAPER UNDER REVIEW:
{summary}

MOST RELATED PAPERS:
{related}"""

# Small stopword set so re-ranking keys on content words, not glue words.
_STOPWORDS = {
    "the", "and", "for", "with", "that", "this", "from", "are", "was", "were", "can",
    "via", "our", "their", "its", "these", "those", "such", "into", "than", "then",
    "using", "use", "used", "based", "model", "models", "method", "methods", "approach",
    "approaches", "learning", "results", "result", "paper", "propose", "proposed",
    "novel", "new", "show", "shows", "shown", "which", "while", "also", "over", "more",
    "most", "many", "both", "between", "across", "improve", "improves", "improved",
}
_WORD_RE = re.compile(r"[a-z0-9][a-z0-9\-]+")


def _terms(text: str) -> set[str]:
    """Significant content tokens (lowercased, len>=3, stopwords removed)."""
    return {w for w in _WORD_RE.findall(text.lower()) if len(w) >= 3 and w not in _STOPWORDS}


def _paper_title(state: PaperState) -> str:
    """The paper's title — first non-empty line of the extracted text."""
    for line in state.get("paper_text", "").splitlines():
        if line.strip():
            return line.strip()[:200]
    return ""


def _fallback_query(state: PaperState) -> str:
    return _paper_title(state) or "machine learning"


def _refine_query(state: PaperState) -> str:
    """Ask the model for a specific query; fall back to the title if it's junk."""
    summary = state.get("summary") or state.get("paper_text", "")[:2000]
    try:
        proposed = text_call(
            _QUERY_PROMPT.format(title=_paper_title(state), summary=summary)
        ).strip()
    except Exception:
        proposed = ""
    proposed = proposed.splitlines()[0].strip().strip('"').strip("'") if proposed else ""
    # Strip sentence fragments: if the model wrote "...blah. keyword1 keyword2",
    # take only the part after the last sentence break (the actual keywords).
    # Requiring whitespace after the period keeps names like "GPT-3.5" intact.
    after_period = re.split(r"\.\s+", proposed)[-1].strip()
    if len(after_period) >= 3:
        proposed = after_period
    # Strip any remaining trailing punctuation
    proposed = re.sub(r"[.!?,;:]+$", "", proposed).strip()
    if 3 <= len(proposed) <= 200:
        return proposed
    return _fallback_query(state)


def _arxiv_id(url: str) -> str:
    """Bare arXiv id without version, e.g. '2410.03595' from '.../2410.03595v1'."""
    return url.rsplit("/", 1)[-1].split("v")[0]


def _rerank(
    papers: list[ArxivPaper], title: str, summary: str, top_n: int
) -> list[ArxivPaper]:
    """Keep the papers lexically closest to THIS paper, dropping self/duplicates.

    Score rewards content-term overlap with our title+summary, weighting overlap
    in a candidate's *title* more heavily than in its abstract.
    """
    paper_key = _terms(title) | _terms(summary)
    title_terms = _terms(title)

    scored: list[tuple[int, ArxivPaper]] = []
    seen_ids: set[str] = set()
    for p in papers:
        pid = _arxiv_id(p.url)
        if pid in seen_ids:
            continue
        seen_ids.add(pid)

        cand_title, cand_abs = _terms(p.title), _terms(p.summary)
        # Drop the paper itself: (near-)identical title.
        if title_terms and len(cand_title & title_terms) / len(title_terms) >= 0.8:
            continue

        score = 3 * len(cand_title & paper_key) + len(cand_abs & paper_key)
        scored.append((score, p))

    scored.sort(key=lambda x: x[0], reverse=True)
    related = [p for s, p in scored if s > 0]
    # If overlap scoring found nothing, fall back to arXiv's own ordering.
    return (related or [p for _, p in scored])[:top_n]


def _format_papers(papers: list[ArxivPaper]) -> str:
    blocks = []
    for i, p in enumerate(papers, 1):
        authors = ", ".join(p.authors[:3]) + (" et al." if len(p.authors) > 3 else "")
        blocks.append(
            f"[{i}] {p.title} ({p.published})\n"
            f"    {authors}\n"
            f"    {p.url}\n"
            f"    {p.summary}"
        )
    return "\n\n".join(blocks)


@logged_node(
    "RELATED_WORK",
    "searching arXiv for related work",
    lambda r: f"{r['related_work_sources'].count('http://arxiv.org')} papers cited",
)
def related_work(state: PaperState) -> dict:
    query = _refine_query(state)

    candidates = None  # None = every attempt failed; [] = arXiv answered with no matches
    for attempt in range(1, _MAX_ATTEMPTS + 1):
        try:
            candidates = search_arxiv(query, max_results=_CANDIDATE_POOL)
            break
        except ArxivError as e:
            if attempt == _MAX_ATTEMPTS:
                logger.warning("arXiv attempt %d/%d failed: %s", attempt, _MAX_ATTEMPTS, e)
                break
            wait = 10 * attempt  # 10s, then 20s
            logger.warning(
                "arXiv attempt %d/%d failed: %s — retrying in %ds", attempt, _MAX_ATTEMPTS, e, wait
            )
            time.sleep(wait)
    if candidates is None:
        logger.warning("arXiv search gave up after %d attempts for query: %r", _MAX_ATTEMPTS, query)
        return {
            "related_work": "Related-work search unavailable (arXiv network error).",
            "related_work_sources": "",
        }

    summary = state.get("summary") or state.get("paper_text", "")[:2000]
    papers = _rerank(candidates, _paper_title(state), summary, _MAX_RESULTS)

    if not papers:
        return {
            "related_work": f"No closely related papers were found on arXiv for query: {query!r}.",
            "related_work_sources": "",
        }

    synthesis = text_call(
        _SYNTHESIS_PROMPT.format(summary=summary, related=_format_papers(papers))
    )
    # Sources are kept separate from the prose so the reviewer can weave the
    # synthesis into its report while the paper list is appended verbatim — a
    # small local model can't be trusted to reproduce 5 links faithfully.
    sources = "\n".join(
        f"- [{p.title}]({p.url}) ({p.published})" for p in papers
    )
    return {"related_work": synthesis, "related_work_sources": sources}
