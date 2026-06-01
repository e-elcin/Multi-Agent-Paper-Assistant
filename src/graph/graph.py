from langgraph.graph import StateGraph, END

from src.extraction.extractor import extract_pdf
from src.graph.state import PaperState
from src.utils.tracing import logged_node
from src.agents.planner import plan
from src.agents.summarizer import summarize
from src.agents.methodology import analyze_methodology
from src.agents.critic import critique
from src.agents.figure_analyst import analyze_figures
from src.agents.related_work import related_work
from src.agents.reviewer import review


@logged_node(
    "EXTRACT",
    "reading PDF, pulling text + figures",
    lambda r: f"{len(r['paper_text']):,} chars, {len(r['figure_paths'])} figures",
)
def _extract(state: PaperState) -> dict:
    text, figures = extract_pdf(state["pdf_path"])
    return {"paper_text": text, "figure_paths": figures}


def build_graph():
    g = StateGraph(PaperState)

    g.add_node("extract", _extract)
    g.add_node("plan", plan)
    g.add_node("summarize", summarize)
    g.add_node("analyze_methodology", analyze_methodology)
    g.add_node("critique", critique)
    g.add_node("analyze_figures", analyze_figures)
    g.add_node("related_work", related_work)
    g.add_node("review", review)

    # Linear spine
    g.set_entry_point("extract")
    g.add_edge("extract", "plan")

    # Fan-out from planner to four parallel analysis agents
    g.add_edge("plan", "summarize")
    g.add_edge("plan", "analyze_methodology")
    g.add_edge("plan", "critique")
    g.add_edge("plan", "analyze_figures")

    # The summarizer feeds the arXiv related-work search (it needs the topic),
    # which then feeds the reviewer. This chain runs in parallel with the other
    # three analysts; the summary still reaches the reviewer via accumulated state.
    g.add_edge("summarize", "related_work")

    # Fan-in: methodology, critique, figures, and related_work must all complete
    # before the final reviewer runs.
    g.add_edge("related_work", "review")
    g.add_edge("analyze_methodology", "review")
    g.add_edge("critique", "review")
    g.add_edge("analyze_figures", "review")

    g.add_edge("review", END)

    return g.compile()
