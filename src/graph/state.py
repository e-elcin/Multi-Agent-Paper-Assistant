from typing import Optional
from typing_extensions import TypedDict


class PaperState(TypedDict):
    pdf_path: str
    paper_text: str
    figure_paths: list[str]
    plan: Optional[str]
    summary: Optional[str]
    methodology: Optional[str]
    critique: Optional[str]
    figure_analysis: Optional[str]
    related_work: Optional[str]
    related_work_sources: Optional[str]
    trust_assessment: Optional[str]
    final_report: Optional[str]
