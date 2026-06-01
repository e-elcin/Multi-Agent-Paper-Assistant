"""Tests for figure-extraction helpers: caption matching, column overlap, and
the figures-dir cleanup. (Full PDF region cropping needs a real PDF and is
exercised manually.)"""
import fitz
import pytest

from src.extraction import extractor


@pytest.mark.parametrize("line", [
    "Figure 1: An example of the method",
    "Fig. 2. Comparison of approaches",
    "Figure 3 | Nature-style caption",
    "figure 4: lowercase still matches",
])
def test_caption_regex_matches_real_captions(line):
    assert extractor._CAPTION_RE.match(line)


@pytest.mark.parametrize("line", [
    "Figure 4 compares the two methods",   # in-text mention, no delimiter
    "Figure 1(a) depicts the pipeline",    # in-text mention, paren not delimiter
    "As shown in the figure above",        # no number
    "Table 1: not a figure",               # tables aren't figures
])
def test_caption_regex_rejects_non_captions(line):
    assert not extractor._CAPTION_RE.match(line)


def test_overlaps_x_true_when_columns_share_extent():
    rect = fitz.Rect(10, 0, 110, 10)        # width 100
    assert extractor._overlaps_x(rect, 0, 200)


def test_overlaps_x_false_when_disjoint():
    rect = fitz.Rect(0, 0, 50, 10)
    assert not extractor._overlaps_x(rect, 100, 200)


def test_clear_figures_dir_removes_images_only(tmp_path):
    (tmp_path / "fig.png").write_bytes(b"x")
    (tmp_path / "old.jpeg").write_bytes(b"x")
    (tmp_path / ".gitkeep").write_text("")
    (tmp_path / "notes.txt").write_text("keep me")

    extractor._clear_figures_dir(tmp_path)

    names = {p.name for p in tmp_path.iterdir()}
    assert names == {".gitkeep", "notes.txt"}   # images gone, non-images kept
