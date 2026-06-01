from pathlib import Path

from src.graph.state import PaperState
from src.llm.client import image_call
from src.utils.tracing import logged_node

# Two-layer defense against publisher chrome: the extractor filters by
# dimension, and we ask the vision model to self-reject anything that
# still slips through (logos, headers, blank/decorative graphics).
_PER_FIGURE_PROMPT = (
    "This image was extracted from a research paper PDF. First decide whether it is "
    "an actual scientific figure (chart, plot, diagram, microscopy image, "
    "experimental photo, schematic, table-as-image), or non-figure chrome "
    "(publisher logo, journal header, ORCID/QR icon, decorative element, blank page).\n\n"
    "If it is NOT a real research figure, reply with exactly this single line and nothing else:\n"
    "SKIP: not a research figure\n\n"
    "Otherwise describe in 3-5 sentences:\n"
    "1. What the figure shows (axes, variables, type of plot)\n"
    "2. The key trend, result, or comparison it illustrates\n"
    "3. How it supports or complicates the paper's main claims"
)

_MAX_FIGURES = 20


@logged_node(
    "FIGURES",
    "analyzing figures with vision model",
    lambda r: f"{r['figure_analysis'].count('**Figure')} figures described",
)
def analyze_figures(state: PaperState) -> dict:
    paths = state.get("figure_paths") or []
    if not paths:
        return {"figure_analysis": "No figures were found in this paper."}

    analyses: list[str] = []
    figure_index = 0
    for path in paths[:_MAX_FIGURES]:
        result = image_call(_PER_FIGURE_PROMPT, path).strip()
        if result.upper().startswith("SKIP"):
            continue
        figure_index += 1
        analyses.append(f"**Figure {figure_index}** (`{Path(path).name}`):\n{result}")

    if not analyses:
        return {"figure_analysis": "No usable research figures were found in this paper."}
    return {"figure_analysis": "\n\n".join(analyses)}
