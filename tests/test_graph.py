"""Smoke test: the graph compiles and wires the expected nodes/edges."""
from src.graph.graph import build_graph


def test_graph_compiles_with_expected_nodes():
    app = build_graph()
    nodes = set(app.get_graph().nodes)
    assert {
        "extract", "plan", "summarize", "analyze_methodology",
        "critique", "analyze_figures", "related_work", "review",
    } <= nodes


def test_related_work_sits_between_summarize_and_review():
    app = build_graph()
    edges = {(e.source, e.target) for e in app.get_graph().edges}
    assert ("summarize", "related_work") in edges
    assert ("related_work", "review") in edges
    # Summarize no longer feeds the reviewer directly.
    assert ("summarize", "review") not in edges
