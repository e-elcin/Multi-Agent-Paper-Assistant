"""Render the architecture diagram for the fast-pipeline branch to docs/.

Outputs:
- docs/architecture.mmd  — Mermaid source
- docs/architecture.png  — rendered PNG (requires internet)

We write the Mermaid source directly rather than deriving it from LangGraph's
auto-generator, which produces cluttered output we can't control.
"""
from pathlib import Path

from src.llm.client import TEXT_MODEL, VISION_MODEL, _TEXT_NUM_CTX, _VISION_NUM_CTX
from src.agents.planner import _HEAD_CHARS


def build_mermaid() -> str:
    return f"""flowchart TD
    %% ── Entry / Extraction ───────────────────────────────────
    S((__start__)):::terminal --> extract
    extract["EXTRACT
    pdf → full text + figures"]:::agent --> plan
    plan["PLAN
    first {_HEAD_CHARS:,} chars
    abstract + intro only"]:::plan

    %% ── Parallel fan-out label ───────────────────────────────
    plan --> fanout
    fanout{{"⚡ parallel fan-out
    all 5 agents start simultaneously"}}:::fanout

    %% ── 5 parallel analysis agents ──────────────────────────
    fanout --> summarize["SUMMARIZE"]:::agent
    fanout --> analyze_methodology["METHODOLOGY"]:::agent
    fanout --> critique["CRITIC"]:::agent
    fanout --> analyze_figures["FIGURES
    vision model"]:::agent
    fanout --> related_work["RELATED WORK
    arXiv search"]:::agent

    %% ── Fan-in to reviewer ───────────────────────────────────
    summarize           --> review
    analyze_methodology --> review
    critique            --> review
    analyze_figures     --> review
    related_work        --> review
    review["REVIEWER
    synthesises final report"]:::agent --> E((__end__)):::terminal

    %% ── Shared Ollama inference layer ────────────────────────
    subgraph ollama["🖥  Shared Ollama Server — localhost:11434"]
        direction LR
        tm["{TEXT_MODEL}
        num_ctx {_TEXT_NUM_CTX:,}"]:::model
        vm["{VISION_MODEL}
        num_ctx {_VISION_NUM_CTX:,}"]:::model
    end

    plan                -. text_call  .-> tm
    summarize           -. text_call  .-> tm
    analyze_methodology -. text_call  .-> tm
    critique            -. text_call  .-> tm
    related_work        -. text_call  .-> tm
    review              -. text_call  .-> tm
    analyze_figures     -. image_call .-> vm

    %% ── Styles ───────────────────────────────────────────────
    classDef terminal fill:#d3f9d8,stroke:#2f9e44,stroke-width:2px,color:#000
    classDef agent    fill:#dbe4ff,stroke:#4c6ef5,stroke-width:2px,color:#000
    classDef plan     fill:#fff3bf,stroke:#e67700,stroke-width:2px,color:#000
    classDef fanout   fill:#f3d9fa,stroke:#9c36b5,stroke-width:2px,color:#000
    classDef model    fill:#ffe8cc,stroke:#d9822b,stroke-width:2px,color:#000
"""


def main() -> None:
    docs = Path("docs")
    docs.mkdir(exist_ok=True)

    mermaid_src = build_mermaid()

    mmd_path = docs / "architecture.mmd"
    mmd_path.write_text(mermaid_src, encoding="utf-8")
    print("Mermaid source written to docs/architecture.mmd")
    print("Paste into https://mermaid.live to view interactively.\n")
    print(mermaid_src)

    try:
        from langchain_core.runnables.graph_mermaid import draw_mermaid_png
        png_bytes = draw_mermaid_png(mermaid_src)
        out = docs / "architecture.png"
        out.write_bytes(png_bytes)
        print(f"PNG written to {out} ({len(png_bytes):,} bytes)")
    except Exception as e:
        print(f"PNG render skipped: {e!r}")
        print("Use docs/architecture.mmd with https://mermaid.live")


if __name__ == "__main__":
    main()
