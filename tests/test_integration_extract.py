"""Integration test: run the real PDF extractor end-to-end on a paper shipped in
data/input_papers/ and assert on the text + cropped figures it produces.

Skipped automatically if the sample PDF isn't present, so the suite stays
portable. This is the one test that touches PyMuPDF and the filesystem for real.
"""
import re
from pathlib import Path

import pytest

from src.extraction.extractor import extract_pdf

_PDF = Path("data/input_papers/ReasoningPapers/ReFT.pdf")
_FIGURE_NAME_RE = re.compile(r"^figure\d+_p\d+\.png$")

pytestmark = pytest.mark.skipif(not _PDF.exists(), reason=f"sample PDF not found: {_PDF}")


@pytest.fixture(scope="module")
def extracted(tmp_path_factory):
    figures_dir = tmp_path_factory.mktemp("figs")
    text, figures = extract_pdf(str(_PDF), figures_dir=str(figures_dir))
    return text, figures, figures_dir


def test_extracts_substantial_text(extracted):
    text, _, _ = extracted
    assert len(text) > 10_000          # ReFT is a full paper, not a fragment
    assert "ReFT" in text or "Reinforced Fine-Tuning" in text


def test_finds_caption_anchored_figures(extracted):
    _, figures, _ = extracted
    # Caption-anchored cropping should find several real figures (not logos).
    assert len(figures) >= 5


def test_figure_files_are_named_and_nonempty(extracted):
    _, figures, figures_dir = extracted
    for path in figures:
        p = Path(path)
        assert _FIGURE_NAME_RE.match(p.name), f"unexpected name: {p.name}"
        assert p.exists() and p.stat().st_size > 0
    # Figures are ordered by figure number, starting at 1.
    assert Path(figures[0]).name.startswith("figure1_")


def test_figures_dir_contains_only_extracted_pngs(extracted):
    _, figures, figures_dir = extracted
    on_disk = {p.name for p in Path(figures_dir).iterdir()}
    assert on_disk == {Path(f).name for f in figures}
