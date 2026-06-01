from src.graph.state import PaperState
from src.llm.client import text_call
from src.utils.tracing import logged_node

_INSTRUCTION = """---
You are a research paper summarizer. Based on the paper above, write a concise summary
(3-5 paragraphs) that covers:
1. The problem being solved and why it matters
2. The proposed approach or method
3. Key experimental results or findings
4. Main conclusions and contributions"""


@logged_node("SUMMARIZER", "generating concise summary", lambda r: f"{len(r['summary']):,} chars")
def summarize(state: PaperState) -> dict:
    prompt = f"{state['paper_text']}\n\n{_INSTRUCTION}"
    return {"summary": text_call(prompt)}
