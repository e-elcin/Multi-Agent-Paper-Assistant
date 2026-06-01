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
from src.agents.trustworthiness import assess_trustworthiness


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
    g.add_node("assess_trustworthiness", assess_trustworthiness)
    g.add_node("review", review)

    # Linear spine
    g.set_entry_point("extract")
    g.add_edge("extract", "plan")

    # Fan-out from planner to five parallel analysis agents.
    # related_work runs directly from plan (not after summarize) so all five
    # branches are the same depth — this ensures review is only triggered once
    # after all branches complete, not twice due to unequal chain lengths.
    # related_work._refine_query already falls back to paper_text when no
    # summary is available, so output quality is unaffected.
    g.add_edge("plan", "summarize")
    g.add_edge("plan", "analyze_methodology")
    g.add_edge("plan", "critique")
    g.add_edge("plan", "analyze_figures")
    g.add_edge("plan", "related_work")

    # Fan-in: all five analyses feed into BOTH reviewer and trustworthiness agent.
    # The two run in parallel — reviewer writes the report, trustworthiness
    # audits the analyses for grounding and consistency, both write to outputs.
    for predecessor in ("summarize", "related_work", "analyze_methodology",
                        "critique", "analyze_figures"):
        g.add_edge(predecessor, "review")
        g.add_edge(predecessor, "assess_trustworthiness")

    g.add_edge("review", END)
    g.add_edge("assess_trustworthiness", END)

    return g.compile()
