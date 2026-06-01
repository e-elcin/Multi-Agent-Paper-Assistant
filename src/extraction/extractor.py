import re

import fitz  # PyMuPDF
from pathlib import Path

# Real research figures in modern papers are overwhelmingly *vector* graphics
# (matplotlib/TikZ output) optionally peppered with small embedded rasters
# (icons, emoji, logos that are part of the figure). Pulling embedded raster
# xrefs via page.get_images() therefore yields the wrong thing: it misses the
# vector figure entirely and instead dumps each decorative icon as its own
# "figure". So we don't extract images by xref at all — we locate each figure
# *caption*, union the graphic elements sitting above it in the same column,
# and render that page region to a cropped PNG. This captures vector and raster
# figures alike and crops them as a human would.

# A caption starts a line with "Figure N" / "Fig. N" followed by a delimiter:
# ":" / "." (e.g. "Figure 1:"), or "|" (Nature style, "Figure 1 | ..."). The
# trailing delimiter is what separates a real caption from an in-text mention
# such as "Figure 4 compares ..." or "Figure 1(a) depicts ..." — those have a
# word or "(" after the number, never a delimiter, so they don't match.
_CAPTION_RE = re.compile(r"^\s*(?:Figure|Fig\.?)\s+(\d+)\s*[:.|]", re.IGNORECASE)

# Tolerances, all in PDF points (1/72").
_X_PAD = 8          # widen the caption's column box when collecting graphics
_MAX_FIG_HEIGHT = 520  # how far above a caption a figure's graphics may reach
_MIN_FIGURE_DIM = 60   # drop slivers (rules, single icons) below this w/h
_RENDER_ZOOM = 2.5     # ~180 dpi crops — crisp enough for the vision model

# Raster formats PyMuPDF can emit. The extractor wipes anything matching these
# at the start of each run so figures from a previous paper can't leak into the
# current analysis.
_IMAGE_EXTENSIONS = {
    ".png", ".jpg", ".jpeg", ".gif", ".bmp",
    ".tif", ".tiff", ".webp", ".jp2", ".jb2", ".pnm", ".pbm", ".pgm", ".ppm",
}


def _clear_figures_dir(figures_dir: Path) -> None:
    """Remove every image file in figures_dir. Preserves .gitkeep and any
    non-image files the user may have placed there."""
    for entry in figures_dir.iterdir():
        if entry.is_file() and entry.suffix.lower() in _IMAGE_EXTENSIONS:
            entry.unlink()


def _overlaps_x(rect: fitz.Rect, x0: float, x1: float) -> bool:
    """True if rect shares meaningful horizontal extent with the [x0, x1] band.

    Requires >30% of the narrower span to overlap so a figure in one column is
    not pulled into a caption in the adjacent column.
    """
    overlap = min(rect.x1, x1) - max(rect.x0, x0)
    return overlap > 0.3 * min(rect.width, x1 - x0)


def _graphic_rects(page: fitz.Page) -> list[fitz.Rect]:
    """All drawable elements on the page: raster placements + vector path bboxes."""
    rects = [fitz.Rect(info["bbox"]) for info in page.get_image_info()]
    for d in page.get_drawings():
        r = d["rect"]
        if not r.is_empty and not r.is_infinite:
            rects.append(r)
    return rects


def _find_captions(page: fitz.Page) -> list[tuple[int, fitz.Rect]]:
    """Return (figure_number, caption_rect) for each figure caption, top-to-bottom."""
    captions: list[tuple[int, fitz.Rect]] = []
    for block in page.get_text("dict")["blocks"]:
        for line in block.get("lines", []):
            text = "".join(span["text"] for span in line["spans"])
            m = _CAPTION_RE.match(text)
            if m:
                captions.append((int(m.group(1)), fitz.Rect(line["bbox"])))
    captions.sort(key=lambda c: c[1].y0)
    return captions


def _figure_regions(page: fitz.Page) -> list[tuple[int, fitz.Rect]]:
    """Locate each figure on the page as (figure_number, crop_rect).

    For each caption, collect graphic elements in the same column lying above it,
    bounded below by the previous caption in that column (so vertically stacked
    figures don't bleed into one another), and union them with the caption line.
    """
    graphics = _graphic_rects(page)
    captions = _find_captions(page)
    regions: list[tuple[int, fitz.Rect]] = []

    for i, (num, cap) in enumerate(captions):
        col_x0, col_x1 = cap.x0 - _X_PAD, cap.x1 + _X_PAD

        # Don't reach above the nearest caption that sits higher in this column.
        top_limit = cap.y0 - _MAX_FIG_HEIGHT
        for j, (_, other) in enumerate(captions):
            if j != i and other.y1 <= cap.y0 and _overlaps_x(other, col_x0, col_x1):
                top_limit = max(top_limit, other.y1)

        members = [
            g for g in graphics
            if _overlaps_x(g, col_x0, col_x1)
            and g.y1 <= cap.y0 + 2          # above the caption (small tolerance)
            and g.y0 >= top_limit           # not above the figure's own ceiling
            and g.width > 3 and g.height > 3  # ignore hairline rules
        ]
        if not members:
            continue

        fig = fitz.Rect(members[0])
        for m in members[1:]:
            fig |= m
        fig |= cap  # keep the caption in the crop for context
        fig.x0 = max(fig.x0, col_x0)
        fig.x1 = min(fig.x1, col_x1)

        if fig.width >= _MIN_FIGURE_DIM and fig.height >= _MIN_FIGURE_DIM:
            regions.append((num, fig))

    return regions


def _extract_raster_images(doc: fitz.Document, figures_dir: Path) -> list[tuple[int, str]]:
    """Fallback for papers whose captions we can't detect: extract embedded
    rasters above a minimum size, as the original implementation did. Returns
    (area, path) so the caller can prefer the largest images."""
    sized: list[tuple[int, str]] = []
    for page_num, page in enumerate(doc):
        for img_index, img in enumerate(page.get_images(full=True)):
            base = doc.extract_image(img[0])
            w, h = base["width"], base["height"]
            if w < 200 or h < 200:  # below any real chart, above typical logos
                continue
            path = figures_dir / f"page{page_num + 1}_img{img_index + 1}.{base['ext']}"
            path.write_bytes(base["image"])
            sized.append((w * h, str(path)))
    sized.sort(key=lambda x: x[0], reverse=True)
    return sized


def extract_pdf(
    pdf_path: str,
    figures_dir: str = "data/extracted_figures",
) -> tuple[str, list[str]]:
    """Return (full_text, figure_paths) extracted from a PDF.

    Figures are located by caption and rendered as cropped page regions, ordered
    by figure number so the most-referenced early figures come first (the
    figure_analyst caps how many it analyzes). If no captions are detectable, we
    fall back to extracting large embedded raster images.
    """
    figures_dir = Path(figures_dir).resolve()
    figures_dir.mkdir(parents=True, exist_ok=True)
    _clear_figures_dir(figures_dir)

    doc = fitz.open(str(pdf_path))
    pages_text: list[str] = []
    # Keep the largest crop per figure number (guards against a stray duplicate).
    best: dict[int, tuple[float, fitz.Page, fitz.Rect]] = {}

    for page in doc:
        pages_text.append(page.get_text())
        for num, rect in _figure_regions(page):
            area = rect.width * rect.height
            if num not in best or area > best[num][0]:
                best[num] = (area, page, rect)

    figure_paths: list[str] = []
    matrix = fitz.Matrix(_RENDER_ZOOM, _RENDER_ZOOM)
    for num in sorted(best):
        _, page, rect = best[num]
        pix = page.get_pixmap(clip=rect, matrix=matrix)
        out = figures_dir / f"figure{num}_p{page.number + 1}.png"
        pix.save(str(out))
        figure_paths.append(str(out))

    if not figure_paths:  # no captions detected — fall back to raster extraction
        figure_paths = [p for _, p in _extract_raster_images(doc, figures_dir)]

    doc.close()
    return "\n\n".join(pages_text).strip(), figure_paths
