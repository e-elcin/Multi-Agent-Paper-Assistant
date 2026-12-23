"""Smoke test: the graph compiles and wires the expected nodes/edges."""
from src.graph import graph as graph_module
from src.graph.graph import build_graph


def test_graph_compiles_with_expected_nodes():
    app = build_graph()
    nodes = set(app.get_graph().nodes)
    assert {
        "extract", "plan", "summarize", "analyze_methodology",
        "critique", "analyze_figures", "related_work", "review",
    } <= nodes


def test_all_analysts_run_in_parallel_between_plan_and_review():
    app = build_graph()
    edges = {(e.source, e.target) for e in app.get_graph().edges}
    for analyst in (
        "summarize", "analyze_methodology", "critique", "analyze_figures", "related_work",
    ):
        assert ("plan", analyst) in edges
        assert (analyst, "review") in edges
    # A summarize -> related_work chain would make the branches unequal in depth
    # and trigger the reviewer twice.
    assert ("summarize", "related_work") not in edges


def test_reviewer_runs_exactly_once(monkeypatch):
    calls = []

    def stub(name, update):
        def node(state):
            calls.append(name)
            return update
        return node

    for name, update in {
        "extract": {"paper_text": "text", "figure_paths": []},
        "plan": {"plan": "p"},
        "summarize": {"summary": "s"},
        "analyze_methodology": {"methodology": "m"},
        "critique": {"critique": "c"},
        "analyze_figures": {"figure_analysis": "f"},
        "related_work": {"related_work": "r", "related_work_sources": ""},
        "review": {"final_report": "done"},
    }.items():
        monkeypatch.setattr(graph_module, "_extract" if name == "extract" else name, stub(name, update))

    result = graph_module.build_graph().invoke({"pdf_path": "paper.pdf"})
    assert result["final_report"] == "done"
    assert calls.count("review") == 1
