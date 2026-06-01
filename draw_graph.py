"""Render the LangGraph architecture diagram to docs/.

Outputs:
- docs/architecture.mmd  — Mermaid source (always written)
- docs/architecture.png  — rendered PNG (requires internet; uses mermaid.ink)

The base diagram from LangGraph only knows about graph nodes. We augment it so
the shared-server / model-sharing layer (src/llm/client.py -> one Ollama server
hosting two models that every agent reuses) is visible in the same diagram.
"""
from pathlib import Path

from src.graph.graph import build_graph
from src.llm.client import (
    TEXT_MODEL,
    VISION_MODEL,
    _TEXT_NUM_CTX,
    _VISION_NUM_CTX,
)

# Which graph node calls which shared model, and through which client helper.
# Keep in sync with src/agents/*.py. "extract" uses no LLM and is omitted.
_TEXT_CALLERS = (
    "plan", "summarize", "analyze_methodology", "critique", "related_work", "review",
)
_VISION_CALLERS = ("analyze_figures",)


def _augment_with_llm_layer(mermaid_src: str) -> str:
    """Inject the shared Ollama server + shared models into the base diagram."""
    lines = [
        '\tsubgraph ollama["Shared Ollama server (localhost:11434)"]',
        f'\t\ttext_model["TEXT_MODEL<br/>{TEXT_MODEL}<br/>num_ctx {_TEXT_NUM_CTX:,}"]:::model',
        f'\t\tvision_model["VISION_MODEL<br/>{VISION_MODEL}<br/>num_ctx {_VISION_NUM_CTX:,}"]:::model',
        "\tend",
    ]
    for node in _TEXT_CALLERS:
        lines.append(f"\t{node} -.->|text_call| text_model;")
    for node in _VISION_CALLERS:
        lines.append(f"\t{node} -.->|image_call| vision_model;")

    block = "\n".join(lines) + "\n"
    style = "\tclassDef model fill:#ffe8cc,stroke:#d9822b,stroke-width:1px\n"

    # Insert the new layer (and its classDef) just before the existing classDefs
    # so LangGraph's own styling lines stay grouped at the end.
    marker = "\tclassDef default"
    idx = mermaid_src.find(marker)
    if idx == -1:
        return mermaid_src + "\n" + block + style
    return mermaid_src[:idx] + block + style + mermaid_src[idx:]


def main() -> None:
    docs = Path("docs")
    docs.mkdir(exist_ok=True)

    app = build_graph()
    graph = app.get_graph()

    mermaid_src = _augment_with_llm_layer(graph.draw_mermaid())
    (docs / "architecture.mmd").write_text(mermaid_src, encoding="utf-8")
    print("=" * 60)
    print("Mermaid source (paste into https://mermaid.live to view):")
    print("=" * 60)
    print(mermaid_src)

    try:
        # Render from our augmented source, not graph.draw_mermaid_png(), which
        # re-derives the base diagram from the graph and would drop the LLM layer.
        from langchain_core.runnables.graph_mermaid import draw_mermaid_png

        png_bytes = draw_mermaid_png(mermaid_src)
        out = docs / "architecture.png"
        out.write_bytes(png_bytes)
        print(f"\nPNG written to {out} ({len(png_bytes):,} bytes)")
    except Exception as e:
        print(f"\nPNG render skipped: {e!r}")
        print("Use the .mmd source above with mermaid.live or a Mermaid plugin.")


if __name__ == "__main__":
    main()
